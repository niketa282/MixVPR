import random

import pytorch_lightning as pl
from torch.utils.data.dataloader import DataLoader
from torchvision import transforms as T
from torchvision.transforms import functional as F
from torchvision.transforms.autoaugment import _apply_op


from dataloaders.GSVCitiesDataset import GSVCitiesDataset
from . import PittsburgDataset
#from . import MapillaryDataset

from prettytable import PrettyTable

class RandomSubset:
    """Apply k randomly chosen transforms from a list, in random order."""
    def __init__(self, transforms, k):
        self.transforms = transforms
        self.k = k

    def __call__(self, img):
        for t in random.sample(self.transforms, self.k):
            img = t(img)
        return img

    def __repr__(self):
        return f"RandomSubset(k={self.k}, transforms={self.transforms})"


class TrivialAugmentBounded:
    """"RandAugment with num_ops ops and a random magnitude from 0 to max per image"""
    
    def __init__(self, maximum_strength=18, num_ops=1):
        self.num_ops = num_ops
        self.randaugment = T.RandAugment(num_ops=num_ops, interpolation=T.InterpolationMode.BILINEAR)
        self.maximum_strength = maximum_strength
   
    def __call__(self, img):
        self.randaugment.magnitude = random.randint(0,self.maximum_strength)
        img = self.randaugment(img)
        return img
       
    def __repr__(self):
        return f"TrivialAugmentBounded(maximum_strength={self.maximum_strength}, num_of_ops={self.num_ops})"

class RandAugmentDropOps(T.RandAugment):
    """RandAugment with some operations removed from its pool."""

    def __init__(self, drop_ops, **kwargs):
        super().__init__(**kwargs)          # passes num_ops, magnitude, interpolation on to RandAugment
        self.drop_ops = drop_ops              # store the list of op names to remove

    def _augmentation_space(self, num_bins, image_size):
        ops = super()._augmentation_space(num_bins, image_size)   # RandAugment's full dict of 14 ops
        for name in self.drop_ops:
            del ops[name]                           # remove this key from the dict
        return ops

    def __repr__(self):
        return f"RandAugmentDropOps(drop_ops={self.drop_ops}, num_ops={self.num_ops})"

class TrivialAugmentWeighted(T.RandAugment):
    """1 operation class with colour operations applied more often"""
    def __init__(self, colour_ops, colour_prob=0.64, maximum_strength=18, **kwargs):
        super().__init__(num_ops=1,**kwargs)
        self.colour_ops = colour_ops
        self.colour_prob = colour_prob
        self.maximum_strength = maximum_strength
    
    def forward(self, img):
        _, height, width = F.get_dimensions(img)
        ops = self._augmentation_space(self.num_magnitude_bins, (height, width))
        names = list(ops.keys())
        weights=[]
        colour_weight = self.colour_prob / len(self.colour_ops)
        other_weight = (1 - self.colour_prob) / (len(names) - len(self.colour_ops))
        for name in names:
             if name in self.colour_ops:
                 weights.append(colour_weight)
             else:
                 weights.append(other_weight)
        op_name = random.choices(names, weights=weights)[0]
        self.last_op = op_name
        magnitudes, signed = ops[op_name]
        strength = random.randint(0, self.maximum_strength)
        magnitude = float(magnitudes[strength].item()) if magnitudes.ndim > 0 else 0.0
        if signed and random.random() < 0.5:
             magnitude *= -1  
        out = _apply_op(img, op_name, magnitude, interpolation=self.interpolation, fill=self.fill)
        return out
    
    def __repr__(self):
        return f"TrivialAugmentWeighted(colour_ops={self.colour_ops}, colour_prob={self.colour_prob}, maximum_strength={self.maximum_strength})"

class ColourPlusOneAugment(T.RandAugment):
    """2 operations: 1 colour/tone op + 1 other op, random order and strength"""
    def __init__(self, colour_ops, maximum_strength=18, **kwargs):
        super().__init__(num_ops=2,**kwargs)
        self.colour_ops = colour_ops
        self.maximum_strength = maximum_strength
    
    def forward(self, img):
        _, height, width = F.get_dimensions(img)
        ops = self._augmentation_space(self.num_magnitude_bins, (height, width))
        colour_names = [name for name in ops if name in self.colour_ops]    
        other_names = [name for name in ops if name not in self.colour_ops] 
        chosen = []
        chosen.append(random.choice(colour_names))
        chosen.append(random.choice(other_names))
        random.shuffle(chosen)
        self.last_ops = chosen
        for op_name in chosen:
            magnitudes, signed = ops[op_name]
            strength = random.randint(0, self.maximum_strength)
            magnitude = float(magnitudes[strength].item()) if magnitudes.ndim > 0 else 0.0
            if signed and random.random() < 0.5:
                magnitude *= -1
            img = _apply_op(img, op_name, magnitude, interpolation=self.interpolation, fill=self.fill)
        return img
    
    def __repr__(self):
        return f"ColourPlusOneAugment(colour_ops={self.colour_ops}, maximum_strength={self.maximum_strength})"
    
                
    
IMAGENET_MEAN_STD = {'mean': [0.485, 0.456, 0.406],
                     'std': [0.229, 0.224, 0.225]}

VIT_MEAN_STD = {'mean': [0.5, 0.5, 0.5], 
                'std': [0.5, 0.5, 0.5]}

TRAIN_CITIES = [
    'Bangkok',
    'BuenosAires',
    'LosAngeles',
    'MexicoCity',
    'OSL',
    'Rome',
    'Barcelona',
    'Chicago',
    'Madrid',
    'Miami',
    'Phoenix',
    'TRT',
    'Boston',
    'Lisbon',
    'Medellin',
    'Minneapolis',
    'PRG',
    'WashingtonDC',
    'Brussels',
    'London',
    'Melbourne',
    'Osaka',
    'PRS',
]


class GSVCitiesDataModule(pl.LightningDataModule):
    def __init__(self,
                 batch_size=32,
                 img_per_place=4,
                 min_img_per_place=4,
                 shuffle_all=False,
                 image_size=(480, 640),
                 num_workers=4,
                 show_data_stats=True,
                 cities=TRAIN_CITIES,
                 mean_std=IMAGENET_MEAN_STD,
                 batch_sampler=None,
                 random_sample_from_each_place=True,
                 val_set_names=['pitts30k_val'],   # CHANGED (3): validate on Pitts30k-val only
                 geo_aug='none', 
                 input='rgb', 
                 ):
        super().__init__()
        self.batch_size = batch_size
        self.img_per_place = img_per_place
        self.min_img_per_place = min_img_per_place
        self.shuffle_all = shuffle_all
        self.image_size = image_size
        self.num_workers = num_workers
        self.batch_sampler = batch_sampler
        self.show_data_stats = show_data_stats
        self.cities = cities
        self.mean_dataset = mean_std['mean']
        self.std_dataset = mean_std['std']
        self.random_sample_from_each_place = random_sample_from_each_place
        self.val_set_names = val_set_names
        self.geo_aug = geo_aug  
        self.save_hyperparameters() # save hyperparameter with Pytorch Lightening

        GEO_AUGS = {
            'none':        None,
            # RandAugment's ops, 1 per image, random magnitude 0–18 (mean 9 = RandAugment's): aims for TrivialAugment's cost with RandAugment's accuracy
            'trivialaugment_bounded': TrivialAugmentBounded(maximum_strength=18),
            'randaugment': T.RandAugment(num_ops=3, interpolation=T.InterpolationMode.BILINEAR),  # original MixVPR default
            'randaugment_random_strength': TrivialAugmentBounded(maximum_strength=18, num_ops=3),
            # Control
            'randaugment_1op': T.RandAugment(num_ops=1, interpolation=T.InterpolationMode.BILINEAR),
             'randaugment_2op': T.RandAugment(num_ops=2, interpolation=T.InterpolationMode.BILINEAR),
            # RQ2: RandAugment without its colour/histogram ops
            'randaugment_no_colour': RandAugmentDropOps(drop_ops=["Color", "Equalize", "Solarize", "Posterize"],
                                                        num_ops=3, interpolation=T.InterpolationMode.BILINEAR),
            # RQ2: drop the tone ops only (Color does nothing in gray)
            'randaugment_no_tone': RandAugmentDropOps(drop_ops=["Equalize", "Solarize", "Posterize"],
                                                        num_ops=3, interpolation=T.InterpolationMode.BILINEAR),
            'trivialaugment_weighted': TrivialAugmentWeighted(colour_ops=["Color", "Equalize", "Solarize", "Posterize"], interpolation=T.InterpolationMode.BILINEAR),
            
            'randaugment_random_strength_2op': TrivialAugmentBounded(maximum_strength=18, num_ops=2),
            
            'colour_plus_one': ColourPlusOneAugment(colour_ops=["Color", "Equalize", "Solarize", "Posterize"], interpolation=T.InterpolationMode.BILINEAR),
            # TrivialAugment (Mueller & Hutter, ICCV 2021): one random op per image, random magnitude, no tuning
            'trivialaugment': T.TrivialAugmentWide(interpolation=T.InterpolationMode.BILINEAR),
           # AugMix (Hendrycks et al., ICLR 2020): 3 chains of 1-3 random ops (severity 3), mixed with random weights and
           # blended with the original image; augmentation only, without the JSD consistency loss. all_ops=True (default)
           # keeps brightness/contrast/colour/sharpness, as in RandAugment and TrivialAugment
            
            'augmix': T.AugMix(interpolation=T.InterpolationMode.BILINEAR),
            'crop':        T.RandomResizedCrop(image_size, scale=(0.7, 1.0), ratio=(0.9, 1.1),
                                               interpolation=T.InterpolationMode.BILINEAR),
            'perspective': T.RandomPerspective(distortion_scale=0.2, p=1.0, interpolation=T.InterpolationMode.BILINEAR),  # decide p (0.5 or 1.0) and state it in methods
            'rotate':      T.RandomRotation(degrees=10, interpolation=T.InterpolationMode.BILINEAR),
            'translate':   T.RandomAffine(degrees=0, translate=(0.05, 0.05), interpolation=T.InterpolationMode.BILINEAR),
            'shear':       T.RandomAffine(degrees=0, shear=(-5, 5, -5, 5), interpolation=T.InterpolationMode.BILINEAR),
            # photometric: applied before any grayscale conversion; random strength on every image, except
            # autocontrast, which has no strength parameter and is therefore applied to half the images
            'brightness':   T.ColorJitter(brightness=(0.6, 1.4)),
            'contrast':     T.ColorJitter(contrast=(0.6, 1.4)),
            'autocontrast': T.RandomAutocontrast(p=0.5),
            'blur':         T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        }
        # combined geometric: k of the five single transforms per image, chosen at random, in random order
        GEO_LIST = [GEO_AUGS['crop'], GEO_AUGS['perspective'], GEO_AUGS['rotate'],
                    GEO_AUGS['translate'], GEO_AUGS['shear']]
        for k in (1, 2, 3):
            GEO_AUGS[f'geo_k{k}'] = RandomSubset(GEO_LIST, k)
        # combined photometric: k of the four single photometric transforms per image, chosen at random, in random order
        PHOT_LIST = [GEO_AUGS['brightness'], GEO_AUGS['contrast'], GEO_AUGS['autocontrast'], GEO_AUGS['blur']]
        for k in (1, 2, 3):
            GEO_AUGS[f'phot_k{k}'] = RandomSubset(PHOT_LIST, k)
        # combined geometric + photometric: k of all nine single transforms per image; k=3 matches RandAugment's num_ops
        GEO_AUGS['all_k3'] = RandomSubset(GEO_LIST + PHOT_LIST, 3)
        # strength sweep: same transforms as 'perspective' (0.2) and 'contrast' (0.6-1.4) at other strengths
        for s in (0.1, 0.3, 0.4):
            GEO_AUGS[f'perspective_{s}'] = T.RandomPerspective(distortion_scale=s, p=1.0,
                                                               interpolation=T.InterpolationMode.BILINEAR)
        for lo, hi in ((0.8, 1.2), (0.4, 1.6), (0.2, 1.8)):
            GEO_AUGS[f'contrast_{lo}-{hi}'] = T.ColorJitter(contrast=(lo, hi))
        # grayscale strength sweep: best single transforms for grayscale, 'shear' (5 deg) and 'brightness' (0.6-1.4)
        for s in (2.5, 7.5, 10):
            GEO_AUGS[f'shear_{s}'] = T.RandomAffine(degrees=0, shear=(-s, s, -s, s),
                                                    interpolation=T.InterpolationMode.BILINEAR)
        for lo, hi in ((0.8, 1.2), (0.4, 1.6), (0.2, 1.8)):
            GEO_AUGS[f'brightness_{lo}-{hi}'] = T.ColorJitter(brightness=(lo, hi))
        if geo_aug not in GEO_AUGS:
            raise ValueError(f"Unknown geo_aug '{geo_aug}'. Options: {list(GEO_AUGS)}")
        
        if input not in ('rgb', 'gray'):
            raise ValueError(f"Unknown input '{input}'. Options: ['rgb', 'gray']")
        to_input = [T.Grayscale(num_output_channels=3)] if input == 'gray' else []
        
        train_ops = [T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR)]
        if GEO_AUGS[geo_aug] is not None:
            train_ops.append(GEO_AUGS[geo_aug])
        train_ops += to_input +[T.ToTensor(), T.Normalize(mean=self.mean_dataset, std=self.std_dataset)]
        self.train_transform = T.Compose(train_ops)

        self.valid_transform = T.Compose([
            T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR)] + to_input +
           [T.ToTensor(), T.Normalize(mean=self.mean_dataset, std=self.std_dataset)])

        self.train_loader_config = {
            'batch_size': self.batch_size,
            'num_workers': self.num_workers,
            'drop_last': False,
            'pin_memory': True,
            'shuffle': self.shuffle_all}

        self.valid_loader_config = {
            'batch_size': self.batch_size,
            'num_workers': self.num_workers//2,
            'drop_last': False,
            'pin_memory': True,
            'shuffle': False}

    def setup(self, stage):
        if stage == 'fit':
            # load train dataloader with reload routine
            self.reload()

            # load validation sets (pitts_val, msls_val, ...etc)
            self.val_datasets = []
            for valid_set_name in self.val_set_names:
                if valid_set_name.lower() == 'pitts30k_test':
                    self.val_datasets.append(PittsburgDataset.get_whole_test_set(
                        input_transform=self.valid_transform))
                elif valid_set_name.lower() == 'pitts30k_val':
                    self.val_datasets.append(PittsburgDataset.get_whole_val_set(
                        input_transform=self.valid_transform))
                #elif valid_set_name.lower() == 'msls_val':
                #    self.val_datasets.append(MapillaryDataset.MSLS(
                #        input_transform=self.valid_transform))
                else:
                    print(
                        f'Validation set {valid_set_name} does not exist or has not been implemented yet')
                    raise NotImplementedError
            if self.show_data_stats:
                self.print_stats()

    def reload(self):
        self.train_dataset = GSVCitiesDataset(
            cities=self.cities,
            img_per_place=self.img_per_place,
            min_img_per_place=self.min_img_per_place,
            random_sample_from_each_place=self.random_sample_from_each_place,
            transform=self.train_transform)

    def train_dataloader(self):
        self.reload()
        return DataLoader(dataset=self.train_dataset, **self.train_loader_config)

    def val_dataloader(self):
        val_dataloaders = []
        for val_dataset in self.val_datasets:
            val_dataloaders.append(DataLoader(
                dataset=val_dataset, **self.valid_loader_config))
        return val_dataloaders

    def print_stats(self):
        print()  # print a new line
        table = PrettyTable()
        table.field_names = ['Data', 'Value']
        table.align['Data'] = "l"
        table.align['Value'] = "l"
        table.header = False
        table.add_row(["# of cities", f"{len(TRAIN_CITIES)}"])
        table.add_row(["# of places", f'{self.train_dataset.__len__()}'])
        table.add_row(["# of images", f'{self.train_dataset.total_nb_images}'])
        print(table.get_string(title="Training Dataset"))
        print()

        table = PrettyTable()
        table.field_names = ['Data', 'Value']
        table.align['Data'] = "l"
        table.align['Value'] = "l"
        table.header = False
        for i, val_set_name in enumerate(self.val_set_names):
            table.add_row([f"Validation set {i+1}", f"{val_set_name}"])
        # table.add_row(["# of places", f'{self.train_dataset.__len__()}'])
        print(table.get_string(title="Validation Datasets"))
        print()

        table = PrettyTable()
        table.field_names = ['Data', 'Value']
        table.align['Data'] = "l"
        table.align['Value'] = "l"
        table.header = False
        table.add_row(
            ["Batch size (PxK)", f"{self.batch_size}x{self.img_per_place}"])
        table.add_row(
            ["# of iterations", f"{self.train_dataset.__len__()//self.batch_size}"])
        table.add_row(["Image size", f"{self.image_size}"])
        print(table.get_string(title="Training config"))
