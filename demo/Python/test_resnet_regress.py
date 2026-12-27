import colorama
import argparse
from pathlib import Path
import numpy as np
import ast
import pandas as pd
import csv
import random
import shutil
import time
from PIL import Image
import cv2
from typing import Callable, Optional, Union
import matplotlib.pyplot as plt
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP

import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset

# Blog:
#	https://blog.csdn.net/fengbingchun/article/details/172779533
#	https://blog.csdn.net/fengbingchun/article/details/173139063

def parse_args():
	parser = argparse.ArgumentParser(description="modify ResNet network for regression")
	parser.add_argument("--task", required=True, type=str, choices=["print_network_structure", "split_dataset", "train", "predict"], help="specify what kind of task")
	parser.add_argument("--layer_number", type=int, default=18, choices=[18, 34, 50, 101, 152], help="layer number")
	parser.add_argument("--class_number", type=int, default=1, help="class number")
	parser.add_argument("--p", type=float, default=0.2, help="dropout rate")
	parser.add_argument("--image_width", type=int, default=512, help="image width")
	parser.add_argument("--image_height", type=int, default=256, help="image height")
	parser.add_argument("--src_path", type=str, help="src dataset path")
	parser.add_argument("--dst_path", type=str, help="dst dataset path")
	parser.add_argument("--csv_file", type=str, help="csv file")
	parser.add_argument("--split_ratio", type=str, default=(0.8,0.2,0.0), help="the ratio of split the data set(train set, validation set, test set), the test set can be 0, but their sum must be 1")
	parser.add_argument("--epochs", type=int, default=5000, help="number of training")
	parser.add_argument("--lr", type=float, default=0.0005, help="learning rate")
	parser.add_argument("--loss_delta", type=float, default=0.5, help="huber loss delta value")
	parser.add_argument("--batch_size", type=int, default=4, help="batch size during training")
	parser.add_argument("--patience", type=int, default=2000, help="number of epochs to wait without improvement in validation metrics before early stopping the training")
	parser.add_argument("--threshold", type=float, default=0.3, help="error margin")
	parser.add_argument("--mean", type=str, default="(0.3345612287002875, 0.3345666960174907, 0.33453341257607583)", help="the mean of the training set of images")
	parser.add_argument("--std", type=str, default="(0.0978723341234747, 0.09788940687476859, 0.09779275245021715)", help="the standard deviation of the training set of images")
	parser.add_argument("--model_name", type=str, help="the model generated during training or the model loaded during prediction")
	parser.add_argument("--pretrained_model", type=str, default="", help="pretrained model loaded during training")
	parser.add_argument("--freeze_backbone", type=int, default=0, choices=[0, 1], help="freeze backbone")

	args = parser.parse_args()
	return args

def conv3x3(in_planes: int, out_planes: int, stride: int = 1, groups: int = 1, dilation: int = 1) -> nn.Conv2d:
	"""3x3 convolution with padding"""
	return nn.Conv2d(
		in_planes,
		out_planes,
		kernel_size=3,
		stride=stride,
		padding=dilation,
		groups=groups,
		bias=False,
		dilation=dilation,
	)

def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
	"""1x1 convolution"""
	return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

class BasicBlock(nn.Module):
	expansion: int = 1

	def __init__(
		self,
		inplanes: int,
		planes: int,
		stride: int = 1,
		downsample: Optional[nn.Module] = None,
		groups: int = 1,
		base_width: int = 64,
		dilation: int = 1,
		norm_layer: Optional[Callable[..., nn.Module]] = None,
	) -> None:
		super().__init__()
		if norm_layer is None:
			norm_layer = nn.BatchNorm2d
		if groups != 1 or base_width != 64:
			raise ValueError("BasicBlock only supports groups=1 and base_width=64")
		if dilation > 1:
			raise NotImplementedError("Dilation > 1 not supported in BasicBlock")
		# Both self.conv1 and self.downsample layers downsample the input when stride != 1
		self.conv1 = conv3x3(inplanes, planes, stride)
		self.bn1 = norm_layer(planes)
		self.relu = nn.ReLU(inplace=True)
		self.conv2 = conv3x3(planes, planes)
		self.bn2 = norm_layer(planes)
		self.downsample = downsample
		self.stride = stride

	def forward(self, x: Tensor) -> Tensor:
		identity = x

		out = self.conv1(x)
		out = self.bn1(out)
		out = self.relu(out)

		out = self.conv2(out)
		out = self.bn2(out)

		if self.downsample is not None:
			identity = self.downsample(x)

		out += identity
		out = self.relu(out)

		return out

class Bottleneck(nn.Module):
	# Bottleneck in torchvision places the stride for downsampling at 3x3 convolution(self.conv2)
	# while original implementation places the stride at the first 1x1 convolution(self.conv1)
	# according to "Deep residual learning for image recognition" https://arxiv.org/abs/1512.03385.
	# This variant is also known as ResNet V1.5 and improves accuracy according to
	# https://ngc.nvidia.com/catalog/model-scripts/nvidia:resnet_50_v1_5_for_pytorch.

	expansion: int = 4

	def __init__(
		self,
		inplanes: int,
		planes: int,
		stride: int = 1,
		downsample: Optional[nn.Module] = None,
		groups: int = 1,
		base_width: int = 64,
		dilation: int = 1,
		norm_layer: Optional[Callable[..., nn.Module]] = None,
	) -> None:
		super().__init__()
		if norm_layer is None:
			norm_layer = nn.BatchNorm2d
		width = int(planes * (base_width / 64.0)) * groups
		# Both self.conv2 and self.downsample layers downsample the input when stride != 1
		self.conv1 = conv1x1(inplanes, width)
		self.bn1 = norm_layer(width)
		self.conv2 = conv3x3(width, width, stride, groups, dilation)
		self.bn2 = norm_layer(width)
		self.conv3 = conv1x1(width, planes * self.expansion)
		self.bn3 = norm_layer(planes * self.expansion)
		self.relu = nn.ReLU(inplace=True)
		self.downsample = downsample
		self.stride = stride

	def forward(self, x: Tensor) -> Tensor:
		identity = x

		out = self.conv1(x)
		out = self.bn1(out)
		out = self.relu(out)

		out = self.conv2(out)
		out = self.bn2(out)
		out = self.relu(out)

		out = self.conv3(out)
		out = self.bn3(out)

		if self.downsample is not None:
			identity = self.downsample(x)

		out += identity
		out = self.relu(out)

		return out

class ResNet(nn.Module):
	# reference: https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py
	def __init__(
		self,
		block: type[Union[BasicBlock, Bottleneck]],
		layers: list[int],
		num_classes: int = 1000,
		p: float = 0,
		zero_init_residual: bool = False,
		groups: int = 1,
		width_per_group: int = 64,
		replace_stride_with_dilation: Optional[list[bool]] = None,
		norm_layer: Optional[Callable[..., nn.Module]] = None,
	) -> None:
		super().__init__()
		if norm_layer is None:
			norm_layer = nn.BatchNorm2d
		self._norm_layer = norm_layer

		self.inplanes = 64
		self.dilation = 1
		if replace_stride_with_dilation is None:
			# each element in the tuple indicates if we should replace
			# the 2x2 stride with a dilated convolution instead
			replace_stride_with_dilation = [False, False, False]
		if len(replace_stride_with_dilation) != 3:
			raise ValueError(
				"replace_stride_with_dilation should be None "
				f"or a 3-element tuple, got {replace_stride_with_dilation}"
			)
		self.groups = groups
		self.base_width = width_per_group
		self.conv1 = nn.Conv2d(3, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False)
		self.bn1 = norm_layer(self.inplanes)
		self.relu = nn.ReLU(inplace=True)
		self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
		self.layer1 = self._make_layer(block, 64, layers[0])
		self.layer2 = self._make_layer(block, 128, layers[1], stride=2, dilate=replace_stride_with_dilation[0])
		self.layer3 = self._make_layer(block, 256, layers[2], stride=2, dilate=replace_stride_with_dilation[1])
		self.layer4 = self._make_layer(block, 512, layers[3], stride=2, dilate=replace_stride_with_dilation[2])
		self.avgpool = nn.AdaptiveAvgPool2d((1, 2))
		self.dropout = nn.Dropout(p=p)
		self.fc = nn.Linear(1024 * block.expansion, num_classes)

		for m in self.modules():
			if isinstance(m, nn.Conv2d):
				nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
			elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
				nn.init.constant_(m.weight, 1)
				nn.init.constant_(m.bias, 0)

		# Zero-initialize the last BN in each residual branch,
		# so that the residual branch starts with zeros, and each residual block behaves like an identity.
		# This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
		if zero_init_residual:
			for m in self.modules():
				if isinstance(m, Bottleneck) and m.bn3.weight is not None:
					nn.init.constant_(m.bn3.weight, 0)  # type: ignore[arg-type]
				elif isinstance(m, BasicBlock) and m.bn2.weight is not None:
					nn.init.constant_(m.bn2.weight, 0)  # type: ignore[arg-type]

	def _make_layer(
		self,
		block: type[Union[BasicBlock, Bottleneck]],
		planes: int,
		blocks: int,
		stride: int = 1,
		dilate: bool = False,
	) -> nn.Sequential:
		norm_layer = self._norm_layer
		downsample = None
		previous_dilation = self.dilation
		if dilate:
			self.dilation *= stride
			stride = 1
		if stride != 1 or self.inplanes != planes * block.expansion:
			downsample = nn.Sequential(
				conv1x1(self.inplanes, planes * block.expansion, stride),
				norm_layer(planes * block.expansion),
			)

		layers = []
		layers.append(
			block(
				self.inplanes, planes, stride, downsample, self.groups, self.base_width, previous_dilation, norm_layer
			)
		)
		self.inplanes = planes * block.expansion
		for _ in range(1, blocks):
			layers.append(
				block(
					self.inplanes,
					planes,
					groups=self.groups,
					base_width=self.base_width,
					dilation=self.dilation,
					norm_layer=norm_layer,
				)
			)

		return nn.Sequential(*layers)

	def _forward_impl(self, x: Tensor) -> Tensor:
		# See note [TorchScript super()]
		x = self.conv1(x)
		x = self.bn1(x)
		x = self.relu(x)
		x = self.maxpool(x)

		x = self.layer1(x)
		x = self.layer2(x)
		x = self.layer3(x)
		x = self.layer4(x)

		x = self.avgpool(x)
		x = torch.flatten(x, 1)
		x = self.dropout(x)
		x = self.fc(x)

		return x

	def forward(self, x: Tensor) -> Tensor:
		return self._forward_impl(x)

	def freeze_backbone(self):
		# freeze backbone, only train fc
		for name, param in self.named_parameters():
			if not name.startswith("fc."):
				param.requires_grad = False # do not calculate the gradient for this parameter, and do not update this parameter via gradient descent

		for param in self.fc.parameters():
			param.requires_grad = True # automatic differentiation allows for the calculation of gradients for this parameter, which can then be updated via an optimizer

	def unfreeze_backbone(self):
		# unfreeze entire network
		for param in self.parameters():
			param.requires_grad = True

def _get_block_layers(layer_number):
	if layer_number == 18:
		return BasicBlock, [2, 2, 2, 2]
	elif layer_number == 34:
		return BasicBlock, [3, 4, 6, 3]
	elif layer_number == 50:
		return Bottleneck, [3, 4, 6, 3]
	elif layer_number == 101:
		return Bottleneck, [3, 4, 23, 3]
	elif layer_number == 152:
		return Bottleneck, [3, 8, 36, 3]
	else:
		raise ValueError(colorama.Fore.RED + f"unsupported layer number: {layer_number}")

def print_network_structure(layer_number, class_number, p, image_width, image_height):
	block, layers = _get_block_layers(layer_number)
	model = ResNet(block, layers, num_classes=class_number, p=p)
	model.eval()

	print("network structure:", model)

	total_params = sum(p.numel() for p in model.parameters())
	print(f"total parameters: {total_params}")
	total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
	print(f"training parameters: {total_trainable_params}")

	def hook_fn(name):
		def fn(module, input, output):
			print(f"{name} output size: {output.shape}")
		return fn

	handles = []
	for name in ["layer1", "layer2", "layer3", "layer4"]:
		layer = getattr(model, name)
		handle = layer.register_forward_hook(hook_fn(name)) # register the callback function with the corresponding network layer
		handles.append(handle)

	x = torch.rand(1, 3, image_height, image_width) # (n,c,h,w)
	with torch.no_grad():
		output = model(x) # when model(x) is executed, PyTorch automatically invokes the registered hooks
		print(f"fc.in_features: {model.fc.in_features}")
		print(f"fc.out_features: {model.fc.out_features}")
		print(f"fc.weight shape: {tuple(model.fc.weight.shape)}")
		print(f"fc.bias shape: {tuple(model.fc.bias.shape)}")
		print(f"result output: {output}; output.shape: {output.shape}; output.type: {output.type()}")

	for handle in handles:
		handle.remove()

def _str2tuple(value):
	if not isinstance(value, tuple):
		value = ast.literal_eval(value) # str to tuple
	return value

def split_dataset(src_path, csv_file, split_ratio, dst_path):
	if src_path is None or not src_path or not Path(src_path).is_dir():
		raise ValueError(colorama.Fore.RED + f"{src_path} is not a directory")
	if csv_file is None or not csv_file or not Path(csv_file).is_file():
		raise ValueError(colorama.Fore.RED + f"{csv_file} is not a file")

	if Path(dst_path).exists():
		raise FileExistsError(colorama.Fore.RED + f"specified directory already exists: {dst_path}")
	Path(dst_path).mkdir(parents=True)
	Path(dst_path + "/train").mkdir(parents=True)
	Path(dst_path + "/val").mkdir(parents=True)
	Path(dst_path + "/test").mkdir(parents=True)

	ratio = _str2tuple(split_ratio)
	if len(ratio) != 3 or abs(ratio[0] + ratio[1] + ratio[2] - 1) > 1e-05:
		raise ValueError(colorama.Fore.RED + f"ratio must have a length of 3 and its elements must sum to 1: {ratio}")

	dataframe = pd.read_csv(csv_file, header=None)
	samples = dataframe.values.tolist() # time,value,image_name
	if len(samples) == 0:
		raise FileNotFoundError(colorama.Fore.RED + f"there is no data in the file: {csv_file}")
	samples.sort(key=lambda f: Path(f[2]).stem)
	print(f"samples length: {len(samples)}; samples0: {samples[0]}")

	images = [img for img in Path(src_path).glob("*.png") if img.is_file()]
	if len(images) == 0:
		raise FileNotFoundError(colorama.Fore.RED + f"there are no matching images in this directory: {src_path}")
	images.sort(key=lambda f: Path(f).stem)
	print(f"images number: {len(images)}, image0: {images[0]}")

	if len(samples) != len(images):
		raise ValueError(colorama.Fore.RED + f"length mismatch: samples:{len(samples)}; images:{len(images)}")

	for i in range(0, len(samples)):
		if samples[i][2] != images[i].name:
			raise ValueError(colorama.Fore.RED + f"name mismatch: samples{i}:{samples[i][2]}; images{i}:{images[i].name}")

	def get_random_sequence():
		length = len(images)
		numbers = list(range(0, length))
		train_sequence = random.sample(numbers, int(length * ratio[0]))

		val_sequence = [x for x in numbers if x not in train_sequence]

		if ratio[2] < 1e-05:
			test_sequence =[]
		else:
			val_sequence = random.sample(val_sequence, int(length * ratio[1]))
			test_sequence = [x for x in numbers if x not in train_sequence and x not in val_sequence]

		return train_sequence, val_sequence, test_sequence

	train_sequence, val_sequence, test_sequence = get_random_sequence()
	print(f"train set number: {len(train_sequence)}; val set number: {len(val_sequence)}; test set number: {len(test_sequence)}")

	def write_and_copy(index_list, folder_name, csv_name):
		with open(csv_name, mode="w", newline="", encoding="utf-8") as file:
			write = csv.writer(file)

			for idx in index_list:
				write.writerow(samples[idx])
				shutil.copy2(images[idx], folder_name)

	def calculate_mean_std(txt_file):
		mean_sum = np.zeros(3, dtype=np.float64)
		std_sum = np.zeros(3, dtype=np.float64)

		for idx in train_sequence:
			img = cv2.imread(str(images[idx]))
			if img is None:
				raise FileNotFoundError(colorama.Fore.RED + f"image file does not exist: {images[idx]}")
			img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
			img = img.astype(np.float64) / 255.0

			mean_sum += img.mean(axis=(0, 1))
			std_sum += img.std(axis=(0, 1))

		mean = mean_sum / len(train_sequence)
		std = std_sum / len(train_sequence)

		with open(txt_file, mode="w", encoding="utf-8") as file:
			file.write(f'--mean "{tuple(mean.tolist())}" --std "{tuple(std.tolist())}"')
		print(f'--mean "{tuple(mean.tolist())}" --std "{tuple(std.tolist())}"')

	write_and_copy(train_sequence, dst_path+"/train", dst_path+"/train.csv")
	write_and_copy(val_sequence, dst_path+"/val", dst_path+"/val.csv")

	if len(test_sequence) != 0:
		write_and_copy(test_sequence, dst_path+"/test", dst_path+"/test.csv")

	calculate_mean_std(dst_path+"/mean_std.txt")

class CustomImageDataset(Dataset):
	def __init__(self, img_dir, csv_file, transform=None):
		self.img_labels = pd.read_csv(csv_file, header=None) # the first row is not a column name
		self.img_dir = img_dir
		self.transform = transform

	def __len__(self):
		return len(self.img_labels)

	def __getitem__(self, index):
		img_name = Path(self.img_dir) / self.img_labels.iloc[index, 2] # column 3 is the image file name
		image = Image.open(img_name) # RGB
		label = self.img_labels.iloc[index, 1] # column 2 is the regression value

		if self.transform:
			image = self.transform(image)

		return image, label

def _load_dataset(dataset_path, mean, std, batch_size):
	mean = _str2tuple(mean)
	std = _str2tuple(std)

	transform = transforms.Compose([
		transforms.ToTensor(),
		transforms.Normalize(mean=mean, std=std), # RGB
	])

	train_dataset = CustomImageDataset(dataset_path+"/train", dataset_path+"/train.csv", transform)
	train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)

	val_dataset = CustomImageDataset(dataset_path+"/val", dataset_path+"/val.csv", transform)
	val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

	return len(train_dataset), len(val_dataset), train_loader, val_loader

def _round2(x):
	return float(Decimal(str(x)).quantize(Decimal("0.00"), rounding=ROUND_HALF_UP))

def _calculate_hit_rate(labels_src, labels_dst, length, threshold):
	assert len(labels_src) == len(labels_dst) and len(labels_src) == length, f"they must be of equal length: {len(labels_src)}, {len(labels_dst)}, {length}"

	count = 0
	for i in range(length):
		if abs(_round2(float(labels_src[i])) - _round2(float(labels_dst[i]))) <= threshold:
			count = count + 1
	return float(count) / length

def _draw_graph(train_losses, train_accuracies, val_losses, val_accuracies, epochs, batch_size, lr, loss_delta):
	plt.subplot(1, 2, 1) # loss
	plt.title("Loss curve")
	plt.xlabel("Epoch Number")
	plt.ylabel("Loss")
	plt.plot(train_losses, color="blue")
	plt.plot(val_losses, color="red")
	plt.legend(["Train Loss", "Val Loss"])

	plt.subplot(1, 2, 2) # accuracy
	plt.title("Accuracy curve")
	plt.xlabel("Epoch Number")
	plt.ylabel("Accuracy")
	plt.plot(train_accuracies, color="blue")
	plt.plot(val_accuracies, color="red")
	plt.legend(["Train Accuracy", "Val Accuracy"])

	now = datetime.now()
	formatted_now = now.strftime("%Y-%m-%d-%H-%M-%S")
	name = "_epochs" + str(epochs) + "_batch" + str(batch_size) + "_lr" + str(lr) + "_loss" + str(loss_delta)

	plt.savefig(formatted_now+name+".png")
	plt.show()

def load_pretrained_backbone(model, pretrained_model):
	# load official PyTorch pre-trained backbone weights, for example resnet18-f37072fd.pth
	checkpoint = torch.load(pretrained_model, map_location="cpu")

	# compatible with various checkpoint formats
	if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
		state_dict = checkpoint["state_dict"]
	elif isinstance(checkpoint, dict) and "model" in checkpoint:
		state_dict = checkpoint["model"]
	else:
		state_dict = checkpoint

	# supports the "module." prefix found in checkpoints saved via DataParallel
	state_dict = {
		key.removeprefix("module."): value
		for key, value in state_dict.items()
	}

	# remove the official ImageNet classification layer
	state_dict = {
		key: value
		for key, value in state_dict.items()
		if not key.startswith("fc.")
	}

	# only load Backbone
	result = model.load_state_dict(state_dict, strict=False)
	print(f"missing keys: {result.missing_keys}; unexpected keys: {result.unexpected_keys}")

def train(src_path, device, layer_number, class_number, p, epochs, batch_size, lr, loss_delta, patience, mean, std, threshold, pretrained_model, freeze_backbone, model_name):
	block, layers = _get_block_layers(layer_number)
	model = ResNet(block, layers, num_classes=class_number, p=p)

	if pretrained_model != "":
		if freeze_backbone == 0:
			model.load_state_dict(torch.load(pretrained_model, map_location="cpu"))
		else:
			load_pretrained_backbone(model, pretrained_model)
			model.freeze_backbone()
	model.to(device)

	if pretrained_model != "" and freeze_backbone == 1:
		optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr) # optimizer only manages the parameters that need to be updated
	else:
		optimizer = optim.AdamW(model.parameters(), lr=lr) # set the optimizer
	criterion = nn.HuberLoss(delta=loss_delta) # set the loss

	# check the frozen status of each module
	# for name, param in model.named_parameters():
	# 	print(f"{name}: requires_grad={param.requires_grad}")

	train_dataset_num, val_dataset_num, train_loader, val_loader = _load_dataset(src_path, mean, std, batch_size)

	train_losses = []
	train_accuracies = []
	val_losses = []
	val_accuracies = []

	highest_accuracy_train = 0.
	minimum_loss_train = 100.
	highest_accuracy_val = 0.
	minimum_loss_val = 100.
	best_epoch_accuracy_train = 0
	best_epoch_loss_train = 0
	best_epoch_accuracy_val = 0
	best_epoch_loss_val = 0

	now = datetime.now()
	formatted_now = now.strftime("%Y-%m-%d-%H-%M-%S")

	with open(formatted_now+"_"+model_name+".txt", mode="w", newline="", encoding="utf-8") as file:
		for epoch in range(epochs):
			epoch_start = time.time()

			train_loss = 0.0 # loss
			val_loss = 0.0
			labels_src = []
			labels_dst = []

			model.train() # set to training mode
			if pretrained_model != "" and freeze_backbone == 1:
				model.eval() # freeze the running state of BatchNorm in the backbone
				# keep Dropout in the regression head in training mode
				model.dropout.train()
				model.fc.train()
			for _, (inputs, labels) in enumerate(train_loader):
				inputs = inputs.to(device)
				labels = labels.to(device, dtype=torch.float).view(-1,1)
				flat = [item[0] for item in labels.tolist()]
				labels_src = labels_src + flat

				outputs = model(inputs) # forward pass
				flat = [item[0] for item in outputs.tolist()]
				labels_dst = labels_dst + flat
				loss = criterion(outputs, labels) # compute loss

				optimizer.zero_grad() # clean existing gradients
				loss.backward() # backpropagate the gradients
				optimizer.step() # update the parameters

				train_loss += loss.item() * inputs.size(0) # compute the total loss

			avg_train_loss = train_loss / train_dataset_num # average training loss
			train_losses.append(avg_train_loss)
			avg_train_acc = _calculate_hit_rate(labels_src, labels_dst, train_dataset_num, threshold)
			train_accuracies.append(avg_train_acc)

			labels_src = []
			labels_dst = []

			model.eval() # set to evaluation mode
			with torch.no_grad():
				for _, (inputs, labels) in enumerate(val_loader):
					inputs = inputs.to(device)
					labels = labels.to(device, dtype=torch.float).view(-1,1)
					flat = [item[0] for item in labels.tolist()]
					labels_src = labels_src + flat

					outputs = model(inputs) # forward pass
					flat = [item[0] for item in outputs.tolist()]
					labels_dst = labels_dst + flat
					loss = criterion(outputs, labels) # compute loss

					val_loss += loss.item() * inputs.size(0) # compute the total loss

			avg_val_loss = val_loss / val_dataset_num # average validation loss
			val_losses.append(avg_val_loss)
			avg_val_acc = _calculate_hit_rate(labels_src, labels_dst, val_dataset_num, threshold) # average validation accuracy
			val_accuracies.append(avg_val_acc)

			epoch_end = time.time()
			print(f"epoch:{epoch+1}/{epochs}; train loss:{avg_train_loss:.6f}, accuracy:{avg_train_acc:.6f}; validation loss:{avg_val_loss:.6f}, accuracy:{avg_val_acc:.6f}; time:{epoch_end-epoch_start:.2f}s; highest acc val: {highest_accuracy_val:.6f}, epoch:{best_epoch_accuracy_val}")
			file.write(f"epoch:{epoch+1}/{epochs}; train loss:{avg_train_loss:.6f}, accuracy:{avg_train_acc:.6f}; validation loss:{avg_val_loss:.6f}, accuracy:{avg_val_acc:.6f}; time:{epoch_end-epoch_start:.2f}s; highest acc val: {highest_accuracy_val:.6f}, epoch:{best_epoch_accuracy_val}\n")

			if highest_accuracy_val <= avg_val_acc:
				torch.save(model.state_dict(), model_name)
				highest_accuracy_val = avg_val_acc
				best_epoch_accuracy_val = epoch + 1
			if minimum_loss_val >= avg_val_loss:
				minimum_loss_val = avg_val_loss
				best_epoch_loss_val = epoch + 1
			if highest_accuracy_train <= avg_train_acc:
				highest_accuracy_train = avg_train_acc
				best_epoch_accuracy_train = epoch + 1
			if minimum_loss_train >= avg_train_loss:
				minimum_loss_train = avg_train_loss
				best_epoch_loss_train = epoch + 1

			if highest_accuracy_train > 0.98 or ((highest_accuracy_train - highest_accuracy_val) > 0.3 and epoch > 50):
				print(colorama.Fore.YELLOW + f"overfitting: highest_accuracy_train:{highest_accuracy_train}; highest_accuracy_val:{highest_accuracy_val}")
				file.write(f"overfitting: highest_accuracy_train:{highest_accuracy_train}; highest_accuracy_val:{highest_accuracy_val}\n")
				break

			if (epoch + 1 - best_epoch_accuracy_val) > patience:
				print(colorama.Fore.YELLOW + f"stop training early: highest_accuracy_train:{highest_accuracy_train}; highest_accuracy_val:{highest_accuracy_val}")
				file.write(f"stop training early: highest_accuracy_train:{highest_accuracy_train}; highest_accuracy_val:{highest_accuracy_val}\n")
				break

		print(f"train: loss:{minimum_loss_train:.6f}, epoch:{best_epoch_loss_train}, acc:{highest_accuracy_train:.6f}, epoch:{best_epoch_accuracy_train};  val: loss:{minimum_loss_val:.6f}, epoch:{best_epoch_loss_val}, acc:{highest_accuracy_val:.6f}, epoch:{best_epoch_accuracy_val}")
		file.write(f"train: loss:{minimum_loss_train:.6f}, epoch:{best_epoch_loss_train}, acc:{highest_accuracy_train:.6f}, epoch:{best_epoch_accuracy_train};  val: loss:{minimum_loss_val:.6f}, epoch:{best_epoch_loss_val}, acc:{highest_accuracy_val:.6f}, epoch:{best_epoch_accuracy_val}\n")
	_draw_graph(train_losses, train_accuracies, val_losses, val_accuracies, epochs, batch_size, lr, loss_delta)

def _get_ground_truth(csv_file):
	ground_truth = {}

	img_labels = pd.read_csv(csv_file, header=None)
	for i in range(len(img_labels)):
		img_name = img_labels.iloc[i, 2]
		label = img_labels.iloc[i, 1]

		ground_truth[img_name] = label
	return ground_truth

class RegressMetrics:
	@staticmethod
	def convert(y_true, y_pred):
		y_true = np.array(y_true)
		y_pred = np.array(y_pred)

		if len(y_true) != len(y_pred):
			raise ValueError(colorama.Fore.RED + f"inconsistent length: {len(y_true)}, {len(y_pred)}")
		return y_true, y_pred

	@staticmethod
	def mae(y_true, y_pred): # Mean Absolute Error
		y_true, y_pred = RegressMetrics.convert(y_true, y_pred)
		return float(np.mean(np.abs(y_true - y_pred)))

	@staticmethod
	def mse(y_true, y_pred): # Mean Squared Error
		y_true, y_pred = RegressMetrics.convert(y_true, y_pred)
		return float(np.mean((y_true - y_pred) ** 2))

	@staticmethod
	def rmse(y_true, y_pred): # Root Mean Squared Error
		return float(np.sqrt(RegressMetrics.mse(y_true, y_pred)))

	@staticmethod
	def r2(y_true, y_pred): # R-squared/Coefficient of Determination
		y_true, y_pred = RegressMetrics.convert(y_true, y_pred)

		ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
		ss_residual = np.sum((y_true - y_pred) ** 2)

		if ss_total == 0:
			if ss_residual == 0:
				return 1.0
			else:
				return 0.0

		return float(1.0 - (ss_residual / ss_total))

	@staticmethod
	def metrics(y_true, y_pred):
		result = {}

		result["MAE"] = float(f"{RegressMetrics.mae(y_true, y_pred):.4f}")
		result["MSE"] = float(f"{RegressMetrics.mse(y_true, y_pred):.4f}")
		result["RMSE"] = float(f"{RegressMetrics.rmse(y_true, y_pred):.4f}")
		result["R2"] = float(f"{RegressMetrics.r2(y_true, y_pred):.4f}")
		return result

def _generate_trend_chart(result):
	value1 = [float(row[0]) for row in result]
	value2 = [float(row[1]) for row in result]

	plt.figure(figsize=(12, 6))
	plt.plot(value1, color="blue", marker=".")
	plt.plot(value2, color="red", marker=".")
	plt.title("Trend Chart", fontsize=16)
	plt.xlabel("index", fontsize=12)
	plt.ylabel("value", fontsize=12)
	plt.legend(["true_value", "predict_value"])

	formatted_now = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
	plt.savefig(formatted_now+".png")
	plt.show()

def predict(src_path, device, model_name, layer_number, class_number, mean, std, threshold, csv_file):
	block, layers = _get_block_layers(layer_number)
	model = ResNet(block, layers, num_classes=class_number)
	model.load_state_dict(torch.load(model_name))
	model.to(device)

	image_names = [f for f in Path(src_path).rglob("*.png") if f.is_file()]
	if len(image_names) == 0:
		raise FileNotFoundError(colorama.Fore.RED + f"there are no matching images in this directory: {src_path}")

	ground_truth = _get_ground_truth(csv_file)

	mean = _str2tuple(mean)
	std = _str2tuple(std)

	print("image name\t\t\tground truth\t\tpredict value\t\tresult")
	count = 0
	result = []; result_true = []; result_pred = []

	now = datetime.now()
	formatted_now = now.strftime("%Y-%m-%d-%H-%M-%S")

	model.eval()
	with torch.no_grad():
		with open("predict_result_" + formatted_now + ".txt", mode="w", newline="", encoding="utf-8") as file:
			writer = csv.writer(file)
			writer.writerow(["image name", "ground truch", "predict value", "result"])

			for image_name in image_names:
				input_image = Image.open(image_name)
				preprocess = transforms.Compose([
					transforms.ToTensor(),
					transforms.Normalize(mean=mean, std=std) # RGB
				])

				input_tensor = preprocess(input_image) # (c,h,w)
				input_batch = input_tensor.unsqueeze(0) # create a mini-batch as expected by the model, (1,c,h,w)
				input_batch = input_batch.to(device)
				output = model(input_batch)

				value1 = _round2(output[0,0].item())
				result_pred.append(value1)
				value2 = ground_truth[Path(image_name).name]
				result_true.append(value2)
				result.append([value2, value1])
				flag = 0
				if abs(value1 - value2) <= threshold:
					flag = 1
					count = count + 1

				diff = f"{(value2-value1):.2f}"
				value2_ = f"{value2:.2f}"
				value1_ = f"{value1:.2f}"
				print(f"{Path(image_name).name}\t\t\t{value2_}\t\t{value1_}\t\t\t{flag}({diff})")
				writer.writerow([Path(image_name).name, value2_, value1_, f"{flag}({diff})"])

			hit_rate = float(count) / len(image_names)
			info = f"total number of predict images: {len(image_names)}, hit rate: {hit_rate * 100:.2f}%; "
			info += f"\nmetrics: {RegressMetrics.metrics(result_true, result_pred)}"
			print(info)
			writer.writerow([info])

	_generate_trend_chart(result)

if __name__ == "__main__":
	colorama.init(autoreset=True)
	args = parse_args()

	if torch.cuda.is_available():
		print(colorama.Fore.GREEN + "Running on GPU")
		device = "cuda"
	else:
		print(colorama.Fore.GREEN + "Running on CPU")
		device = "cpu"

	if args.task == "print_network_structure":
		print_network_structure(args.layer_number, args.class_number, args.p, args.image_width, args.image_height)
	elif args.task == "split_dataset":
		split_dataset(args.src_path, args.csv_file, args.split_ratio, args.dst_path)
	elif args.task == "train":
		train(args.src_path, device, args.layer_number, args.class_number, args.p, args.epochs, args.batch_size, args.lr, args.loss_delta, args.patience, args.mean, args.std, args.threshold, args.pretrained_model, args.freeze_backbone, args.model_name)
	elif args.task == "predict":
		predict(args.src_path, device, args.model_name, args.layer_number, args.class_number, args.mean, args.std, args.threshold, args.csv_file)

	print(colorama.Fore.GREEN + "====== execution completed ======")
