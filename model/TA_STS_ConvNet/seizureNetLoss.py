# -*- coding: utf-8 -*-
"""
Created on Mon Apr 26 09:51:34 2021

@author: phantom
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable

class CE_Loss(nn.Module):
    def __init__(self):
        super(CE_Loss, self).__init__()
        self.crossEntropy = nn.CrossEntropyLoss(reduction='sum')
    
    def forward(self, output, label):
        """
        Forward pass with automatic format conversion.
        
        Args:
            output: Model output, can be:
                - [batch_size, num_classes]: standard logits
                - [batch_size, 1]: single probability/logit
                - [batch_size]: 1D probability
            label: Ground truth labels [batch_size] or [batch_size, 1]
                Values should be in range [0, num_classes)
        """
        # Ensure output and label are on same device
        device = output.device
        label = label.to(device)
        
        # Ensure label is 1D and integer type.
        # Use reshape(-1) to keep batch-size-1 as [1] instead of scalar [].
        label = label.reshape(-1).long()
        
        # Convert output to 2D logits if needed
        if output.dim() == 1:
            # Single value output: convert to [batch_size, 2] for binary classification
            batch_size = output.size(0)
            output_2d = torch.stack([torch.zeros(batch_size, device=device), output], dim=1)
            output = output_2d
        elif output.dim() == 2 and output.size(1) == 1:
            # [batch_size, 1] output: convert to [batch_size, 2]
            zeros = torch.zeros_like(output)
            output = torch.cat([zeros, output], dim=1)
        elif output.dim() != 2:
            raise ValueError(f"Output must be 1D or 2D, got shape {output.shape}")
        
        # Validate label range and batch-size consistency
        if output.size(0) != label.size(0):
            raise ValueError(
                f"Batch size mismatch: output batch_size={output.size(0)}, label batch_size={label.size(0)}"
            )

        # Validate label range
        num_classes = output.size(1)
        label_min, label_max = label.min().item(), label.max().item()
        
        if label_max >= num_classes or label_min < 0:
            print(f"\n[ERROR] Label values out of range!")
            print(f"  Label range: [{label_min}, {label_max}]")
            print(f"  Expected range: [0, {num_classes-1}]")
            print(f"  Output shape: {output.shape}")
            print(f"  Label shape: {label.shape}")
            print(f"  Label sample (first 10): {label[:10]}")
            raise ValueError(f"Label values must be in [0, {num_classes-1}], got range [{label_min}, {label_max}]")
        
        CE_loss = self.crossEntropy(output, label)
        return CE_loss

class BCE_Loss(nn.Module):
    def __init__(self):
        super(BCE_Loss, self).__init__()
        self.crossEntropy = nn.BCELoss()
        # self.crossEntropy = nn.BCEWithLogitsLoss()
    def forward(self, output, label):
        BCE_loss = self.crossEntropy(output,label.float())
        return BCE_loss

class FocalLoss(nn.Module):
    """
    This criterion is a implemenation of Focal Loss, which is proposed in 
    Focal Loss for Dense Object Detection.

        Loss(x, class) = - \alpha (1-softmax(x)[class])^gamma \log(softmax(x)[class])

    The losses are averaged across observations for each minibatch.

    Args:
        alpha(1D Tensor, Variable) : the scalar factor for this criterion
        gamma(float, double) : gamma > 0; reduces the relative loss for well-classiﬁed examples (p > .5), 
                                putting more focus on hard, misclassiﬁed examples
        size_average(bool): By default, the losses are averaged over observations for each minibatch.
                            However, if the field size_average is set to False, the losses are
                            instead summed for each minibatch.

    """
    def __init__(self, class_num=2, alpha=None, gamma=2, size_average=False):
        super(FocalLoss, self).__init__()
        if alpha is None:
            self.alpha = Variable(torch.ones(class_num, 1))
        else:
            if isinstance(alpha, Variable):
                self.alpha = alpha
            else:
                self.alpha = Variable(alpha)
        self.gamma = gamma
        self.class_num = class_num
        self.size_average = size_average

    def forward(self, inputs, targets):
        N = inputs.size(0)
        C = inputs.size(1)
        P = F.softmax(inputs, dim=1)

        class_mask = inputs.data.new(N, C).fill_(0)
        class_mask = Variable(class_mask)
        ids = targets.view(-1, 1)
        class_mask.scatter_(1, ids.data, 1.)
        if inputs.is_cuda and not self.alpha.is_cuda:
            self.alpha = self.alpha.cuda()
        alpha = self.alpha[ids.data.view(-1)]

        probs = (P*class_mask).sum(1).view(-1,1)

        log_p = probs.log()
        batch_loss = -alpha*(torch.pow((1-probs), self.gamma))*log_p 
        if self.size_average:
            loss = batch_loss.mean()
        else:
            loss = batch_loss.sum()
        return loss
