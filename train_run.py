import torch
import torch.nn as nn
from train import train_one_epoch, validate_one_epoch
import datasets
import pandas as pd
from model import DenseNet

# hyper_parameters setting
device = 'cuda' if torch.cuda.is_available() else 'cpu'
epoch = 90
model = DenseNet().to(device)
optimizer = torch.optim.SGD(model.parameters(),lr = 0.1,momentum = 0.9,weight_decay = 1e-4)
criterion = nn.CrossEntropyLoss()
scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer,[30,60],0.1)
train_loader = datasets.train_dataloader
val_loader = datasets.val_dataloader
history = {
        'epoch': [],
        'train_loss': [],
        'train_accuracy': [],
        'val_loss': [],
        'val_accuracy': []
    }
best_val_loss = [0,float('inf')]
count = 0

#training
for epo in range(epoch):
    if epo == 0:
        print(f'device: {device}')
    # best val_loss compare
    train_loss, train_accuracy = train_one_epoch(
        model=model,
        dataloader=train_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epoch=epo
    )

    val_loss, val_accuracy = validate_one_epoch(
        model=model,
        dataloader=val_loader,
        criterion=criterion,
        device=device
    )
    scheduler.step()
    # result saving
    history['epoch'].append(epo+1)
    history['train_loss'].append(train_loss)
    history['train_accuracy'].append(train_accuracy)
    history['val_loss'].append(val_loss)
    history['val_accuracy'].append(val_accuracy)

    print('-'*80)
    print(f'epoch: {epo+1} train_loss: {train_loss:4f} val_loss: {val_loss:4f} train_accuracy: {train_accuracy:4f} val_accuracy: {val_accuracy:4f}')

# extract best model
    if val_loss <= best_val_loss[1]:
        best_val_loss[0] = epo + 1
        best_val_loss[1] = val_loss
        count += 1

        # save model
        save_model_path = f'/home/user/ImageNet-classification/DenseNet/best_models/best_model.pth'
        torch.save(model.state_dict(), save_model_path)
        print('save model complete')
        print(f'model change number: {count}')
        print(val_loss)
df = pd.DataFrame(history)
df.to_pickle('/home/user/ImageNet-classification/DenseNet/log/training_log.pkl')
df.to_csv('/home/user/ImageNet-classification/DenseNet/log/training_log.csv', index=False)
print('history saving complete')