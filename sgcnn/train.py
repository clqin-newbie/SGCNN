
import os
import time
import pandas as pd 
import copy
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
import torch
from torch_geometric.data import DataLoader
from tools import my_print, print1
import sgcnn.models as models
from sgcnn.utils import model_summary
import yaml

################################################################################
#  Training functions
################################################################################

##Train step, runs model in train mode
def training(device, model, optimizer, loader, loss_method):
    model.train()
    loss_all = 0
    count = 0
    model.to(device)
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        pred = model(data)
        
        # readout layer
        # print(data.y.shape, output.shape)
        loss = getattr(F, loss_method)(pred, data.y.squeeze())

        loss.backward()
        loss_all += float(loss) * pred.size(0)
        # torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
        
        optimizer.step()
        count = count + pred.size(0)
    mean_loss = loss_all / count  # 平均损失
    return mean_loss


##Evaluation step, runs model in eval mode 
def evaluating(device, loader, model, loss_method, rst_flg=False):
    model.eval()
    loss_all = 0
    count = 0
    model.to(device)
    pred_list = []
    y_list = []
    for data in loader:
        data = data.to(device)
        with torch.no_grad():
            pred = model(data)
            # readout layer
            pred_list += pred.cpu().tolist()
            # print(data.y)
            y_list += data.y.cpu().tolist()
            loss = getattr(F, loss_method)(pred, data.y)
            loss_all += float(loss) * pred.size(0)
            count = count + pred.size(0)
    mean_loss = loss_all / count
    if rst_flg:
        pd.DataFrame([pred_list, y_list]).T.to_csv("./results/y_pred.csv", index=False)
    return mean_loss


##Model trainer
def train(
        device, 
        model, 
        optimizer, 
        scheduler, 
        loss, 
        train_loader, 
        val_loader, 
        epochs
        ):

    best_val_error = np.inf
    model_best = model
    ##Start training over epochs loop
    pbar = tqdm(range(1, epochs + 1))
    for epoch in pbar:
        
        lr = scheduler.optimizer.param_groups[0]["lr"]

        train_start = time.time()
        # Train model
        train_error = training(device, model, optimizer, train_loader, loss)
        
        ##Train loop timings
        epoch_time = time.time() - train_start

        # Get validation performance
        val_error = evaluating(device, val_loader, model, loss)
  
        ##remember the best val error and save model and checkpoint        
        if val_error < best_val_error:
            model_best = copy.deepcopy(model.cpu())

        ##scheduler on train error
        scheduler.step(train_error)

        ##Print performance
        # print()
        pbar.set_description("Processing:")
        
        print("Learning Rate: {:.6f}, Training Error: {:.5f}, Val Error: {:.5f}, Time per epoch (s): {:.5f}\n".format(
                        lr, train_error, val_error, epoch_time))

    return model_best


##Pytorch model setup
def model_setup(dataset, model_params, train_params, model_name):
    # 建立模型
    model = getattr(models, model_name)(
        dataset, **(model_params if model_params is not None else {})
        )
   
    # 加载已保存的模型
    if train_params['load_model']:
        assert os.path.exists(train_params['model_path']), "Saved model not found"
        checkpoint = torch.load(train_params['model_path'], weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        # 冻结参数，放开最后的linear
        for param in model.parameters():
            param.requires_grad = False
        for lin in model.post_lin_list:
            for param in lin.parameters():
                param.requires_grad = True
        # optimizer.load_state_dict(saved['optimizer_state_dict'])

    my_print('Model') 
    model_summary(model)  # 模型的信息打印
    return model


##Pytorch loader setup
def split_dataset(train_params, dataset):
    """划分数据集"""
    # 划分数据集
    dataset_size = len(dataset)
    train_size = int(dataset_size * train_params['train_ratio'])
    val_size = int(dataset_size * train_params['val_ratio'])
    test_size = dataset_size - train_size - val_size

    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split( 
                                            dataset,[train_size, val_size, test_size]
                                            )
    
    print("train length:", train_size,"val length:", val_size,"test length:",test_size)
    ##Load data
    train_loader = DataLoader(train_dataset, batch_size=train_params['batch_size'], shuffle=True, pin_memory=True) 
    val_loader = DataLoader(val_dataset, batch_size=train_params['batch_size'], shuffle=True, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=train_params['batch_size'], shuffle=False, pin_memory=True)
    return train_loader, val_loader, test_loader


def predictor(
        device,
        dataset, 
        model_name,
        params=None
        ):
    loader = DataLoader(dataset, batch_size=1024, pin_memory=True)
     # 加载模型参数
    with open('model.yml', 'r') as f:
        model_params = yaml.load(f, Loader=yaml.FullLoader) 
    print(model_params)
    model_params = model_params[model_name]
    model = model_setup(               
                    dataset,
                    model_params,
                    params,
                    model_name
                )
    val_error = evaluating(device, loader, model, params["loss"], rst_flg=True)

###Regular training with train, val, test split
def trainer(      
        device,
        dataset,
        model_name,
        train_params=None
        ):
    
    ##Set up loader
    train_loader, val_loader, test_loader = split_dataset(
        train_params,
        dataset
        )  
    
    # 加载模型参数
    with open('model.yml', 'r') as f:
        model_params = yaml.load(f, Loader=yaml.FullLoader) 
    model_params = model_params[model_name]
 
    ##Set up model
    model = model_setup(               
                dataset,
                model_params,
                train_params,
                model_name
            )
    
    ##Set-up optimizer & scheduler
    optimizer = getattr(torch.optim, train_params["optimizer"])(
        model.parameters(),
        lr=train_params["lr"],
        **train_params["optimizer_args"]
        )
    

    scheduler = getattr(torch.optim.lr_scheduler, train_params["scheduler"])(
        optimizer, 
        **train_params["scheduler_args"]
        )
    
    ##Start training
    model = train(
                device,
                model,
                optimizer,
                scheduler,
                train_params["loss"],
                train_loader,
                val_loader,
                train_params["epochs"]
            )
    
    # 存储模型
    torch.save(
                    {
                        "state_dict": model.state_dict()
                    },
                    train_params['model_save_path']
                )

    ## Get test error
    test_error = evaluating(device, test_loader, model, train_params["loss"], rst_flg=True)
    print("\nTest Error: {:.5f}".format(test_error))
    print1()
    my_print('ending')

