from torch.nn import Module
from torch.nn import Identity
from torch.nn import Linear
from torch.nn import Dropout
from torch.nn import ReLU
from torch.nn import Sequential
from torch.nn import Sigmoid

class ObjectDetector(Module):
    def __init__(self, baseModel, numClasses):
        super(ObjectDetector, self).__init__()
        self.baseModel = baseModel
        self.numClasses = numClasses
        
        regressorFeatures = baseModel.fc.in_features
        self.baseModel.fc = Identity()
        
        # Regressor head
        self.regressor = Sequential(
            Linear(regressorFeatures, 128),
            ReLU(),
            Linear(128, 64),
            ReLU(),
            Linear(64, 32),
            ReLU(),
            Linear(32, 4),
            Sigmoid()
        )
        
        # Classifier head
        self.classifier = Sequential(
            Linear(regressorFeatures, 512),
            ReLU(),
            Dropout(),
            Linear(512, 512),
            ReLU(),
            Dropout(),
            Linear(512, self.numClasses)
        )
        
    def forward(self, x):
        features = self.baseModel(x)
        bboxes = self.regressor(features)
        classLogits = self.classifier(features)
        return (bboxes, classLogits)