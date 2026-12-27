# NN_Test
**This project contains some deep learning code**
## deep learning code(C++)
- Perceptron
- BP(Back Propagation)
- CNN(Convolutional Neural Networks)
- Linear Regression(gradient descent、least squares)
- Naive Bayes Classifier(sex classification)
- Logistic Regression(gradient descent, Batch/Mini Batch)
- KNN(K-Nearest Neighbor, classification)
- PCA(Principal Components Analysis)
- single hidden layer(two categories)
- K-Means
- Decision Tree(CART)
- YOLOv8/YOLO11(OpenCV DNN, libtorch, onnxruntime, OpenVINO)
	- Classify
	- Object Detection
	- Instance Segmentation
	- OBB
## mathematical formula's implement with C++
- Linear Algebra
	- transpose
	- determinant
	- adjoint matrix
	- inverse matrix
	- norm(vector、matrix)
	- eigenvalues/eigenvectors(real symmetric matrix)
	- SVD(Singular Value Decomposition)
	- pseudoinverse
	- trace
- Probability
	- mean、variance、standard deviation
	- covariance matrix
- Activation Function
	- logistic sigmoid function
	- softplus function
	- ReLU(rectified linear unit)
	- Leaky ReLUs(leaky rectified linear units)
	- ELUs(Exponential linear units)
	- softmax function
	- tanh(Hyperbolic tangent)
- Loss Function
	- MSE(Mean Square Error)
	- Cross-Entropy
- Optimization
	- BGD(Batch Gradient Descent)
	- SGD(Stochastic Gradient Descent)
	- MBGD(Mini-batch Gradient Descent)
	- SGD with Momentum
	- AdaGrad(Adaptive Gradient)
	- RMSProp(Root Mean Square Propagation)
	- Adadelta(an adaptive learning rate method)
	- Adam(Adaptive Moment Estimation)
	- AdaMax(a variant of Adam based on the infinity norm)
	- NAG(Nesterov Accelerated Gradient)
	- Nadam(Nesterov-accelerated Adaptive Moment Estimation)
- Layers
	- Dropout
	- LRN(Local Response Normalization)
	- BN(Batch Normalization)
- common algorithm
	- Brute Force(string match)
	- Triangle similarity(monocular ranging)
## Database convert to Images or Images conver to Database
- MNIST
- CIFAR10/CIFAR100
- ORL Faces Database
## open source library's usage(C++)
- tiny-cnn [GitHub](https://github.com/nyanp/tiny-cnn)
- tiny-dnn [GitHub](https://github.com/tiny-dnn/tiny-dnn)
- libsvm [GitHub](https://github.com/cjlin1/libsvm)
- tensorrt infer [GitHub](https://github.com/shouxieai/infer)
- ollama-hpp[GitHub](https://github.com/jmont-dev/ollama-hpp)
- OpenCV [GitHub](https://github.com/opencv/opencv)
	- Logistic Regression
	- Support Vector Machines(SVM)
	- KNN(K-Nearest Neighbor)
	- Decision Tree
	- PCA(Principal Components Analysis)
	- k-means
## Python code(support windows and linux platform)
- Universal Configuration
	- Installation(Anaconda)
		```
		conda create -n NN_Test python=3.9
		conda activate NN_Test
		git clone https://github.com/fengbingchun/NN_Test
		cd NN_Test/demo/Python
		pip install -r requirements.txt
		```
	- Code
		- [KNN(K-Nearest Neighbor)](demo/Python/test_knn_classification.py)
		- [Decision Tree(CART)](demo/Python/test_decision_tree_classification.py)
		- [PCA(Principal Components Analysis)](demo/Python/test_pca.py)
		- k-means
			- [k-means](demo/Python/test_k-means.py)
			- [k-menas opencv](demo/Python/test_k-means_opencv.py)
		- [txt to csv](demo/Python/test_txt_to_csv_convert.py)
		- [XGBoost Regress](demo/Python/test_xgboost.py)
		- [K-Fold Cross-Validation](demo/Python/test_k-fold.py)
		- [McNemar's Test](demo/Python/test_mcnemar_test.py)
		- [Ensemble Learning](demo/Python/test_ensemble_learning.py)
- MediaPipe
	- Installation(Anaconda)
		```
		conda create -n MediaPipe python=3.9
		conda activate MediaPipe
		pip install mediapipe
		pip install requests
		git clone https://github.com/fengbingchun/NN_Test
		cd NN_Test/demo/Python
		```
	- Code
		- [face monocular ranging](demo/Python/test_mediapipe_midas_face_monocular_ranging.py)
- Ollama
	- Installation(Anaconda)
		```
		conda create --name ollama python=3.10 -y
		conda activate ollama
		pip install ollama
		pip install colorama chromadb tqdm
		pip install sentence-transformers
		pip install langchain==1.0.0 langchain-huggingface langchain-chroma langchain-ollama jq
		pip install torch==2.6.0 transformers==4.57.0 torchvision==0.21.0 opencv-python==4.10.0.84 timm sentencepiece scikit-image
		pip install accelerate>=0.26.0
		pip install labelme2coco onnx
		```
	- Code
		- [sync ollama interface](demo/Python/test_ollama_sync.py)
		- [ollama rag](demo/Python/test_ollama_rag.py)
		- [ollama rag: sentence_transformers](demo/Python/test_ollama_rag_sentence-transformers.py)
		- [langchain rag](demo/Python/test_rag_langchain.py)
		- [Transformers pipeline](demo/Python/test_transformers_pipeline.py)
		- [Transformers Detect model convert to ONNX](demo/Python/test_transformers_detect_model_convert_to_onnx.py)
		- [Transformers Detect model train](demo/Python/test_transformers_train_object_detect.py)
		- [CocoDataset class](demo/Python/test_labelme2coco_CocoDataset.py)
		- [PyTorch set seed](demo/Python/test_set_seed.py)
- Ultralytics
	- Installation(Anaconda):Note:after configuring according to the following commands, you need to downgrade the versions of OpenCV and NumPy: opencv-python: 4.10.0.84; numpy: 1.26.4
		```
		# cpu
		conda create --name ultralytics-env python=3.10 -y
		conda activate ultralytics-env
		pip install ultralytics==8.4.142
		pip install colorama
		pip install openvino==2026.0.0 # keep the same version as libopenvino
		pip install nncf==2.8.0 # openvino INT8 need

		# cuda
		# install cuda 11.8
		# install cudnn v8.7.0: copy the contents of bin,include,lib/x64 cudnn directories to the corresponding CUDA directories
		# install tensorrt 8.5.3.1:
		#	copy the contents of bin,include,lib/*.lib,lib/*.dll tensorrt directories to the corresponding CUDA directories
		# 	enter the python directory: pip install tensorrt-8.5.3.1-cp310-none-win_amd64.whl
		conda create --name ultralytics-env-cuda python=3.10 -y
		conda activate ultralytics-env-cuda
		conda install pytorch==2.2.2 torchvision==0.17.2 torchaudio==2.2.2 pytorch-cuda=11.8 -c pytorch -c nvidia
		pip install ultralytics==8.4.142
		pip install colorama
		pip install openvino==2026.0.0 # keep the same version as libopenvino
		pip install nncf==2.8.0 # openvino INT8 need
		pip install openpyxl # write excel file
		pip install moviepy # parse video file
		pip install torch-pruning==1.6.0
		pip install scikit-image

		git clone https://github.com/fengbingchun/NN_Test
		cd NN_Test/demo/Python
		```
	- Code
		- [LabelMe JSON to YOLOv8 TXT: Detect](demo/Python/test_labelme2yolov8_detect.py)
		- [EISeg JSON to YOLOV8 TXT: Segment](demo/Python/test_eiseg2yolov8_segment.py)
		- [YOLOv8/YOLO11/YOLO26 train: detect/segment/classify/obb/semantic/pose/depth](demo/Python/test_yolo.py)
		- [YOLOv8/YOLO11/YOLO26 predict: detect/segment/classify/obb/semantic/pose/depth](demo/Python/test_yolo.py)
		- [YOLOv8 segment onnxruntime predict](demo/Python/test_yolov8_segment_onnxruntime_predict.py)
		- [image classify: include AlexNet, ResNet, DenseNet](demo/Python/test_classify.py)
		- [YOLOv8 preprocess: detect/segment](demo/Python/test_yolov8_preprocess.py)
		- [YOLOv8 postprocess: detect/segment](demo/Python/test_yolov8_postprocess.py)
		- [PyTorch learning rate warmup](demo/Python/test_learning_rate_warmup.py)
		- [model pruning: Torch-Pruning](demo/Python/test_model_pruning_torch-pruning.py)
		- [knowledge distillation: classify](demo/Python/test_model_knowledge_distillation.py)
		- [model quantization: PTQ](demo/Python/test_model_quantization_ptq.py)
		- [image similarity algorithms](demo/Python/test_image_similarity_algorithms.py)
		- [PyTorch model convert to OpenVINO](demo/Python/test_model_convert_pytorch_openvino.py)
		- [TorchMetrics's usage](demo/Python/test_torchmetrics.py)
		- [ResNet regress](demo/Python/test_resnet_regress.py)
		- [ResNet regress Freeze Backbone](demo/Python/test_resnet_regress.py)
- PaddleOCR
	- Installation(Anaconda)
		```
		conda create --name paddleocr python=3.10 -y
		conda activate paddleocr
		pip install paddlepaddle==3.3.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ # only CPU
		pip install paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu118/ # CUDA 11.8
		pip install paddleocr==3.5.0 # only basic OCR and document image preprocessing capabilities are needed
		pip install "paddleocr[all]" # requires all optional capabilities such as document parsing, document comprehension, document translation, and key information extraction
		```
	- Code
		- [character recognition](demo/Python/test_paddleocr.py)
- InsightFace
	- Installation(Anaconda)
		```
		conda create --name insightface python=3.12 -y
		conda activate insightface
		python -m pip install -U insightface
		python -m pip install -U "insightface[privateframe]"
		python -m pip install -U "insightface[gui]"
		```
	- Code
		- [face detect/align/landmarks/recognize](demo/Python/test_insightface.py)
		- [gender/age](demo/Python/test_insightface.py)
## The project support platform
- Windows10 64 bits: it can be directly build with VS2026 in windows10 64bits
- Linux(temporarily suspended for maintenance):
	- DatasetToImage support cmake build(file position: prj/linux_cmake_DatasetToImage)
	- Math support cmake build(file position: prj/linux_cmake_Math)
	- tiny-cnn support cmake build(file position: prj/linux_cmake_tiny-cnn)
	- tiny-dnn support cmake build(file position: prj/linux_cmake_tiny-dnn)
	- NN support cmake build(file position: prj/linux_cmake_NN)
## Windows VS Screenshot
![](prj/x86_x64_vc12/Screenshot.png)

## Blog: [fengbingchun](https://blog.csdn.net/fengbingchun/category_3185667.html)
