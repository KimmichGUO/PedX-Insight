import hashlib

import torch
import torchvision.transforms as transforms
from SGDepth.models.sgdepth import SGDepth

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WEIGHTS = 'modules/sidewalk/weights/sgdepth_model.pth'
# The published checkpoint predates PyTorch 1.6. PyTorch reads that format only with
# weights_only=False, which can run code from the file, so it is allowed for these bytes alone.
WEIGHTS_SHA256 = '21acb728e94f48745da65f60dc3ab5aaec9036ce8ed5f07ff43510ce253fd692'


def load_checkpoint(path=WEIGHTS, map_location='cpu'):
    with open(path, 'rb') as f:
        known = hashlib.file_digest(f, 'sha256').hexdigest() == WEIGHTS_SHA256
    return torch.load(path, map_location=map_location, weights_only=not known)


class SGDepth_Model:
    """Semantic segmentation with the SGDepth checkpoint (19 Cityscapes classes)."""

    def __init__(self):
        self.num_classes = 20

        with torch.no_grad():
            # The checkpoint holds every weight, so no ImageNet weights are needed.
            self.model = SGDepth(weights_init='scratch')
            checkpoint = load_checkpoint(map_location=device)
            self.model.load_state_dict({k: checkpoint[k] for k in self.model.state_dict()})
            self.model = self.model.eval().to(device)

        print("SGDepth model loaded!")

    def load_image(self, frame):

        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)

        transform = torch.nn.Sequential(
            transforms.Resize((192, 640)),
            transforms.Normalize(mean, std))

        frame = transforms.ToTensor()(frame[...,::-1].copy())
        image = transform(frame)
        image = image.unsqueeze(0).to(device)

        # structure of batch:
        image_dict = {('color_aug', 0, 0): image}
        image_dict[('color', 0, 0)] = image
        image_dict['purposes'] = [['segmentation', ]]
        image_dict['num_classes'] = torch.tensor([self.num_classes])
        image_dict['domain_idx'] = torch.tensor(0)
        self.batch = (image_dict,)

    def inference(self, frame):
        """Class id map (192 x 640) of a BGR frame."""
        self.load_image(frame)

        with torch.no_grad():
            output = self.model(self.batch)

        segs_pred = output[0]['segmentation_logits', 0]
        return torch.argmax(segs_pred.exp(), dim=1)[0].cpu().numpy()
