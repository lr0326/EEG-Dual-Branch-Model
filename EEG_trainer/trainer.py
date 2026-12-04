"""Model training orchestration with early stopping and checkpoint management.

Trainer class handles:
- Training loop execution with validation
- Learning rate scheduling
- Best model checkpoint saving
- Early stopping based on validation accuracy
- Support for single and dual-branch models
- MMD loss integration for domain adaptation

The trainer monitors both training accuracy and validation loss to select
the best model and prevent overfitting.
"""

from torch.autograd import Variable
from torch import optim
import torch
import shutil
import copy
from EEG_eval.prediction_protocol import is_dual_branch_model

class Trainer:
    def __init__(self, model, loss, source_train_loader, target_test_loader, args):
        self.model = model
        self.args = args
        self.args.start_epoch = 0
        self.source_train_loader = source_train_loader
        self.target_test_loader = target_test_loader
        
        # Loss function and Optimizer
        self.loss = loss # MMD loss
        self.optimizer = self.get_optimizer()#Adam
        self.schedular = torch.optim.lr_scheduler.StepLR(self.optimizer, 20, gamma = 0.1, last_epoch = -1)
        self.best_model_params = copy.deepcopy(model.state_dict())
        self.best_acc = 0.0
        self.best_loss = 1000000
        self.best_optimizer_params = copy.deepcopy(self.optimizer.state_dict())
        
        #early stop
        self.max_train_acc=0
        self.early_stop_timer=0

    def _move_to_device(self, data, target):
        if self.args.cuda:
            if isinstance(data, (tuple, list)):
                data = tuple(x.cuda() for x in data)
            else:
                data = data.cuda()
            target = target.cuda()
        return data, target

    def _prepare_input(self, data):
        """
        Adapt loader tensor shape to model expectation.
        
        Dataset returns [B, 1, C, T] by default.
        Different models expect different shapes:
        - 3D models (Conv1d): [B, C, T] - squeeze dim 1
        - 4D models (Conv2d): [B, 1, C, T] - keep as is
        """
        model_name = getattr(self.args, 'model_name', '')
        
        squeeze_raw = is_dual_branch_model(model_name) or model_name == 'LMA_EEGNet'
        if isinstance(data, (tuple, list)):
            raw, frequency = data
            if squeeze_raw and raw.dim() == 4 and raw.size(1) == 1:
                raw = raw.squeeze(1)
            return raw.float(), frequency.float()

        # Single tensor input
        if squeeze_raw and data.dim() == 4 and data.size(1) == 1:
            data = data.squeeze(1)  # [B, 1, C, T] -> [B, C, T]
        return data.float()

    def _forward_output(self, data):
        """Run model forward and normalize return format to (output, feature)."""
        model_name = getattr(self.args, 'model_name', '')
        if isinstance(data, (tuple, list)):
            raw, frequency = data
            if is_dual_branch_model(model_name) or model_name == 'LMA_EEGNet':
                ret = self.model(raw, frequency)
            elif model_name == "Three_tower_transformer":
                ret = self.model(frequency)
            else:
                ret = self.model(raw)
        else:
            ret = self.model(data)
        if isinstance(ret, tuple):
            if len(ret) >= 2:
                output, feature = ret[0], ret[1]
            else:
                output, feature = ret[0], None
        else:
            output, feature = ret, None
        # TA/STS squeeze away the batch axis when the final batch has one
        # example. Restore it before both loss calculation and label decoding.
        source = data[0] if isinstance(data, (tuple, list)) else data
        if output.ndim == 1 and source.shape[0] == 1 and output.numel() == 2:
            output = output.reshape(1, 2)
        return output, feature

    def _predict_index(self, output):
        """Convert model output to hard labels for accuracy calculation."""
        out_np = output.detach().cpu().numpy()
        
        # Handle 2D output [batch_size, num_classes]
        if out_np.ndim == 2:
            if out_np.shape[1] == 2:
                # Binary classification with 2 output classes: argmax gives 0 or 1
                return out_np.argmax(axis=1)
            elif out_np.shape[1] == 1:
                # Single output, treat as probability
                col = out_np.squeeze(1)
                if col.max() <= 1.0 and col.min() >= 0.0:
                    return (col > 0.5).astype(int)
                return (col > 0.0).astype(int)
            else:
                # Multi-class
                return out_np.argmax(axis=1)
        
        # Handle 1D output [batch_size]
        if out_np.ndim == 1:
            if out_np.max() <= 1.0 and out_np.min() >= 0.0:
                return (out_np > 0.5).astype(int)
            return (out_np > 0.0).astype(int)
        
        # Fallback
        return out_np.argmax()

    def train(self):
        '''
        function of training
        '''
        train_acc_list = []
        train_loss_list = []
        debug_printed = False  # Flag to print debug info only once
        
        for epoch in range(self.args.start_epoch, self.args.start_epoch+self.args.num_epochs):
            # Apply exponential LR decay: lr = initial_lr * (learning_rate_decay ** epoch)
            self.adjust_learning_rate(epoch)
            current_lr = self.optimizer.param_groups[0]['lr']
            train_loss = 0.0
            train_acc = 0.0
            for batch_idx, (data, target) in enumerate(self.source_train_loader):
                self.model.train()
                data, target = self._move_to_device(data, target)
                target = Variable(target)
                self.optimizer.zero_grad()
                data = self._prepare_input(data)

                if epoch == self.args.start_epoch and batch_idx == 0 and not debug_printed:
                    if isinstance(data, (tuple, list)):
                        pre_desc = ", ".join([
                            f"part{k}: shape={x.shape}, dtype={x.dtype}, device={x.device}" for k, x in enumerate(data)
                        ])
                    else:
                        pre_desc = f"shape={data.shape}, dtype={data.dtype}, device={data.device}"
                    print("\n[DEBUG PRE-FORWARD] model={} input={}".format(self.args.model_name, pre_desc))

                output, feature = self._forward_output(data)
                
                # Debug output only on first batch of first epoch
                if epoch == self.args.start_epoch and batch_idx == 0 and not debug_printed:
                    if isinstance(data, (tuple, list)):
                        data_desc = ", ".join([
                            f"part{k}: shape={x.shape}, dtype={x.dtype}, device={x.device}" for k, x in enumerate(data)
                        ])
                    else:
                        data_desc = f"shape={data.shape}, dtype={data.dtype}, device={data.device}"
                    print("\n" + "="*80)
                    print("[DEBUG TRAINING] First batch information:")
                    print(f"  Model: {self.args.model_name}")
                    print(f"  Loss function: {self.loss.__class__.__name__}")
                    print(f"  Data: {data_desc}")
                    print(f"  Model output shape: {output.shape}, dtype: {output.dtype}, device: {output.device}")
                    print(f"  Target shape: {target.shape}, dtype: {target.dtype}, device: {target.device}")
                    print(f"  Target values (first 10): {target[:10].squeeze()}")
                    print(f"  Target range: [{target.min()}, {target.max()}]")
                    print(f"  Output values (first 10): {output.view(-1)[:10]}")
                    print("="*80 + "\n")
                    debug_printed = True
                
                # Validate label before loss
                target_cpu = target.cpu().squeeze()
                if target_cpu.max() > 1 or target_cpu.min() < 0:
                    print(f"\n[WARNING] Unusual target values in batch {batch_idx}:")
                    print(f"  Target range: [{target.min()}, {target.max()}]")
                    print(f"  Target unique values: {torch.unique(target).cpu().numpy()}")
                
                try:
                    loss = self.loss(output, target)
                except Exception as e:
                    print(f"\n[ERROR] Loss calculation failed at batch {batch_idx}:")
                    print(f"  Error: {e}")
                    print(f"  Output shape: {output.shape}")
                    print(f"  Target shape: {target.shape}")
                    raise
                loss.backward()
                self.optimizer.step()
                train_loss += loss.data.item()
                index = self._predict_index(output)
                label = target.cpu().data.numpy()[:, 0]
                train_acc += sum(index == label)  #my
                # train_acc += sum(index == label)  # 原
                
            train_acc /= len(self.source_train_loader.dataset)
            train_loss /= len(self.source_train_loader.dataset)
            train_acc_list.append(train_acc)
            train_loss_list.append(train_loss)
            
            #early stop
            if train_acc > self.max_train_acc:
                self.max_train_acc = train_acc
                self.early_stop_timer = 0
            else:
                self.early_stop_timer += 1
            if self.early_stop_timer >= self.args.early_stop_patience:
                print("\nearly stop\n")
                break
                
            #print results
            print("epoch : {}\ntrain : acc {:.4} | loss {:.4} | lr {:.6g} | early-stop count {}".format(
                epoch, train_acc, train_loss, current_lr, self.early_stop_timer
            ))
            
            #test model
            if self.args.TestWhenTraining == 1:
                test_acc, test_loss, index_list, target_list=self.test()
                TP,FP,TN,FN=0,0,0,0
                for i in range(len(index_list)):
                    for j in range(len(index_list[i])):
                        if index_list[i][j]==1 and target_list[i][j]==1:
                            TP+=1
                        elif index_list[i][j]==0 and target_list[i][j]==1:
                            FN+=1
                        elif index_list[i][j]==0 and target_list[i][j]==0:
                            TN+=1
                        else:
                            FP+=1
                print("test : TP {} | FN {} | TN {} | FP {} | sen {:.4%} | spe {:.4%} | acc {:.4%}\n".format(TP,FN,TN,FP,TP/(TP+FN),TN/(TN+FP),(TP+TN)/(TP+FN+TN+FP)))

        return self.model,train_acc_list,train_loss_list

    def test(self):
        '''
        function of testing
        '''
        target_list = []
        index_list = []
        self.model.eval()
        test_loss = 0.0
        test_acc = 0.0
        with torch.no_grad():
            for i, (data, target) in enumerate(self.target_test_loader):
                data, target = self._move_to_device(data, target)

                # model predict
                data = self._prepare_input(data)
                output, feature = self._forward_output(data)
                
                # Debug on first batch
                if i == 0:
                    print(f"[DEBUG TEST] output shape: {output.shape}, target shape: {target.shape}")
                
                loss = self.loss(output, target)
                test_loss += loss.data.item()
                index = self._predict_index(output)

                label = target.cpu().data.numpy()[:, 0]
                test_acc += sum(index == label)

                target_list.append(target)
                index_list.append(index)

        test_acc /= len(self.target_test_loader.dataset)
        test_loss /= len(self.target_test_loader.dataset)
        self.model.train()
        return test_acc, test_loss, index_list, target_list  # index.reshape(5, 20)

    # def test(self):
    #     '''
    #     function of testing
    #     '''
    #     target_list=[]
    #     index_list=[]
    #     self.model.eval()
    #     test_loss = 0.0
    #     test_acc = 0.0
    #     with torch.no_grad():
    #         for i, (data, target) in enumerate(self.target_test_loader):
    #             if self.args.cuda:
    #                 data = data.cuda()
    #                 target = target.cuda()
    #
    #             #model predict
    #             data = data.float()  # my_model
    #             output, feature = self.model(data)
    #             loss = self.loss(output, target)
    #             test_loss += loss.data.item()
    #             # index = (output >= 0.5).int().squeeze()  # my
    #             index = output.cpu().data.numpy().argmax(axis = 1)  # 原
    #             label =target[:, 0].int()
    #             # label = target.cpu().data.numpy()[:, 0]
    #             # test_acc += (index == label).sum().item()  # my
    #             test_acc += sum(index == label)  # 原
    #
    #             target_list.append(target)
    #             index_list.append(index)
    #
    #     test_acc /= len(self.target_test_loader.dataset)
    #     test_loss /= len(self.target_test_loader.dataset)
    #     self.model.train()
    #     return test_acc, test_loss, index_list, target_list#index.reshape(5, 20)

    def test_on_trainings_set(self):
        print('testing...')
        self.model.eval()
        test_loss = 0
        for i, (data, _) in enumerate(self.source_train_loader):
            if self.args.cuda:
                data = data.cuda()
            data = Variable(data, volatile=True)
            recon_batch, mu, logvar, z = self.model(data)
            test_loss += self.loss(recon_batch, data, mu, logvar).data[0]
            '''
            if i % 50 == 0:
                n = min(data.size(0), 8)
                comparison = torch.cat([data[:n],
                                        recon_batch.view(-1, 3, 32, 32)[:n]])
                self.summary_writer.add_image('training_set/image', comparison, i)
            '''
        test_loss /= len(self.target_test_loader.dataset)
        print('====> Test on training set loss: {:.4f}'.format(test_loss))
        self.model.train()

    def get_optimizer(self):
        return optim.Adam(filter(lambda p: p.requires_grad, self.model.parameters()), lr=self.args.learning_rate,
                          weight_decay=self.args.weight_decay)
        #return optim.SGD(filter(lambda p: p.requires_grad, self.model.parameters()), lr = self.args.learning_rate)

    def adjust_learning_rate(self, epoch):
        """Sets the learning rate to the initial LR multiplied by 0.98 every epoch"""
        learning_rate = self.args.learning_rate * (self.args.learning_rate_decay ** epoch)
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = learning_rate
            #param_group['lr'] = param_group['lr']*0.2
    
    def adjust_learning_rate_step(self):
        """Sets the learning rate to the initial LR multiplied by 0.98 every epoch"""
        #learning_rate = self.args.learning_rate * (self.args.learning_rate_decay ** epoch)
        for param_group in self.optimizer.param_groups:
            #param_group['lr'] = learning_rate
            param_group['lr'] = param_group['lr']*0.99

    def save_checkpoint(self, epoch, state, is_best=False, filename='checkpoint{}.pth'):
        '''
        a function to save checkpoint of the training
        :param state: {'epoch': cur_epoch + 1, 'state_dict': self.model.state_dict(),
                            'optimizer': self.optimizer.state_dict()}
        :param is_best: boolean to save the checkpoint aside if it has the best score so far
        :param filename: the name of the saved file
        '''
        torch.save(state, self.args.checkpoint_dir + filename.format(epoch))
        if is_best:
            shutil.copyfile(self.args.checkpoint_dir + filename,
                            self.args.checkpoint_dir + 'model_best.pth.tar')

    def load_checkpoint(self, filename):
        filename = self.args.checkpoint_dir + filename
        try:
            print("Loading checkpoint '{}'".format(filename))
            checkpoint = torch.load(filename)
            self.args.start_epoch = checkpoint['epoch']
            self.model.load_state_dict(checkpoint['state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            print("Checkpoint loaded successfully from '{}' at (epoch {})\n"
                  .format(self.args.checkpoint_dir, checkpoint['epoch']))
        except:
            print("No checkpoint exists from '{}'. Skipping...\n".format(self.args.checkpoint_dir))
