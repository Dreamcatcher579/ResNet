import torch
import torch.nn as nn
import torch.optim as optim
import torch.amp as amp
import torchvision
import torchvision.transforms as transforms
from easydict import EasyDict as edict
import time
import os

from model import resnet18
from model import resnet34

cfg = edict({
    'data_path': './flowers/train',
    'test_path': './flowers/test',
    'HEIGHT': 224,
    'WIDTH': 224,
    'RESIZE_MIN': 256,
    'batch_size': 4,
    'num_class': 5,
    'epoch_size': 10,
    'num_workers': 1,
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'prefix': 'resnet34.pth'
})


def main():
    torch.manual_seed(42)
    torch.cuda.empty_cache()
    torch.backends.cuda.matmul.fp32_precision = 'tf32'
    torch.backends.cudnn.benchmark = True

    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),

        transforms.Resize(cfg.RESIZE_MIN),
        transforms.CenterCrop((cfg.HEIGHT, cfg.WIDTH)),

        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    transform_test = transforms.Compose([
        transforms.Resize(cfg.RESIZE_MIN),
        transforms.CenterCrop((cfg.HEIGHT, cfg.WIDTH)),

        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

    train = torchvision.datasets.ImageFolder(root=cfg.data_path, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(train, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
                                              pin_memory=True, persistent_workers=True, prefetch_factor=2)

    test = torchvision.datasets.ImageFolder(root=cfg.test_path, transform=transform_test)
    testloader = torch.utils.data.DataLoader(test, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers,
                                             pin_memory=True, persistent_workers=True, prefetch_factor=2)

    cfg.num_class = len(train.classes)
    net = resnet34(cfg.num_class).to(cfg.device)
    if os.path.isfile(cfg.prefix):
        net.load_state_dict(torch.load(cfg.prefix))

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=5)
    scaler = amp.GradScaler(cfg.device)

    start_total = time.time()
    for epoch in range(cfg.epoch_size):
        epoch_start = time.time()

        losses = []
        running_loss = 0.0
        for i, inp in enumerate(trainloader):
            inputs, labels = inp
            inputs, labels = inputs.to(cfg.device), labels.to(cfg.device)
            optimizer.zero_grad()

            with amp.autocast(cfg.device):
                outputs = net(inputs)
                loss = criterion(outputs, labels)
            losses.append(loss.item())

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            if (i + 1) % 100 == 0 and i > 0:
                print(f'Loss: [{epoch + 1}, {i + 1}] (epoch, minibatch):', running_loss / 100)
                running_loss = 0.0

        avg_loss = sum(losses) / len(losses)
        scheduler.step(avg_loss)

        epoch_time = time.time() - epoch_start
        print(f'Epoch {epoch + 1} completed in {epoch_time:.2f} sec (avg loss {avg_loss:.4f})\n')

        if (epoch + 1) % 5 == 0 and epoch > 0:
            torch.save(net.state_dict(), cfg.prefix)

    torch.cuda.empty_cache()
    torch.save(net.state_dict(), cfg.prefix)
    total_time = time.time() - start_total
    print(f'Finished training in {total_time / 60:.2f} minutes total\n')

    total = 0
    correct = 0

    net.eval()
    with torch.no_grad():
        torch.cuda.reset_peak_memory_stats()
        for data in testloader:
            images, labels = data
            images, labels = images.to(cfg.device), labels.to(cfg.device)
            outputs = net(images)

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print('Accuracy: ', 100 * (correct / total), '%')


if __name__ == "__main__":
    main()
