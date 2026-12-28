"""Shared two-way spatial CA + ASL + patient RFS; seven variants and B1 no-CA control; FRACAL not applied."""
from dataclasses import dataclass, asdict
from pathlib import Path
from contextlib import nullcontext
import hashlib
import json
import os
import random
import shutil
import tempfile
import time
import zipfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.transforms import functional as TF
from sklearn.metrics import f1_score, roc_auc_score

LABELS = list('NDGCAHMO')
VARIANTS = ('A0', 'A1', 'A2', 'A3', 'A4', 'B0', 'B1')
PROTOCOL = 'resnet50_clahe_crop10_official_train3500_cv5_asl_rfs_ca_v2'


@dataclass(frozen=True)
class Config:
    seed: int = 42
    image_size: int = 512
    crop_threshold: int = 10
    batch_size: int = 16
    workers: int = 2
    max_epochs: int = 30
    patience: int = 7
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    dropout: float = 0.30
    amp: bool = True
    pretrained: bool = True
    cache: bool = True
    loss_name: str = 'asl'
    asl_gamma_neg: float = 4.0
    asl_gamma_pos: float = 1.0
    asl_clip: float = 0.05
    asl_detach_focusing: bool = True
    sampling_method: str = 'patient_rfs'
    rfs_threshold: float = 0.10
    use_cross_attention: bool = True
    ca_dimension: int = 256
    ca_heads: int = 4
    ca_residual_scale: float = 0.10


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def atomic_save(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    torch.save(data, temp); os.replace(temp, path)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def worker_seed(worker_id):
    value = torch.initial_seed() % (2**32)
    random.seed(value); np.random.seed(value); cv2.setNumThreads(0)


def rng_state(generator):
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                loader=generator.get_state())


def restore_rng(state, generator):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu()); generator.set_state(state['loader'].cpu())
    if torch.cuda.is_available() and state['cuda']:
        torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda']])


def read_manifest(path):
    df = pd.read_csv(path).sort_values('patient_id').reset_index(drop=True)
    assert len(df) == df.patient_id.nunique() == 5000
    assert df.subset.value_counts().to_dict() == {'training':3500,'on_site':1000,'off_site':500}
    assert np.isin(df[LABELS], [0,1]).all()
    assert df[LABELS].sum(axis=1).gt(0).all()
    assert df.loc[df.subset.ne('training'),'fold_cv5'].eq(-1).all()
    dev = df.loc[df.subset.eq('training')]
    assert len(dev)==3500 and set(dev.fold_cv5)=={0,1,2,3,4}
    for side in ['left_image','right_image']:
        assert df[side].is_unique
        for name in df[side]:
            p=Path(name)
            assert not p.is_absolute() and '..' not in p.parts
    assert not set(df.left_image) & set(df.right_image)
    return df


def split_frames(frame, fold):
    assert fold in range(5), 'Expected fold 0..4'
    dev=frame.subset.eq('training')
    train=frame.loc[dev & frame.fold_cv5.ne(fold)].copy()
    val=frame.loc[dev & frame.fold_cv5.eq(fold)].copy()
    # Combined only for disjointness checks; evaluation always separates subsets.
    test=frame.loc[~dev].copy()
    ids=[set(x.patient_id) for x in (train,val,test)]
    assert not (ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2])
    assert len(train)+len(val)==3500 and len(test)==1500
    assert test.subset.value_counts().to_dict()=={'on_site':1000,'off_site':500}
    return train,val,test


def find_images(frame, explicit=None, input_root=Path('/kaggle/input'), cache_root=Path('/kaggle/temp/oia_odir_cv5')):
    probes=[frame.loc[frame.subset.eq(s),'left_image'].iloc[0] for s in ['training','off_site','on_site']]
    needed=set(frame.left_image)|set(frame.right_image)
    def good(root): return all((root/p).is_file() for p in probes)
    if explicit:
        root=Path(explicit)
        if not good(root): raise ValueError('IMAGE_ROOT must contain Training Set, Off-site Test Set, On-site Test Set')
        return root
    roots=[p.parent for p in input_root.rglob('Training Set') if p.is_dir() and good(p.parent)]
    if len(roots)==1: return roots[0]
    if len(roots)>1: raise ValueError('Multiple OIA-ODIR copies found. Set IMAGE_ROOT explicitly.')
    # Three probe images can exist even when a previous ZIP extraction was interrupted.
    if good(cache_root) and all((cache_root/name).is_file() for name in needed): return cache_root
    archives=[]
    for p in input_root.rglob('*.zip'):
        with zipfile.ZipFile(p) as z:
            if any(n.endswith('/'+probes[0]) or n==probes[0] for n in z.namelist()): archives.append(p)
    if len(archives)!=1:
        raise FileNotFoundError('Attach the COMPLETE OIA-ODIR dataset or OIA-ODIR.zip as Kaggle Input; set IMAGE_ROOT if needed.')
    cache_root.mkdir(parents=True,exist_ok=True)
    found=set()
    with zipfile.ZipFile(archives[0]) as z:
        for info in z.infolist():
            for marker in ['Training Set/Images/','Off-site Test Set/Images/','On-site Test Set/Images/']:
                at=info.filename.find(marker)
                if at<0: continue
                name=info.filename[at:]
                if name in needed:
                    assert name not in found, 'Duplicate image in archive'
                    dest=cache_root/name;dest.parent.mkdir(parents=True,exist_ok=True)
                    temp=dest.with_name(dest.name+'.extracting')
                    with z.open(info) as source, temp.open('wb') as target: shutil.copyfileobj(source,target)
                    os.replace(temp,dest)
                    found.add(name)
                break
    assert found==needed, 'Archive lacks required fundus photographs'
    return cache_root


def inventory(frame, root):
    h=hashlib.sha256()
    for name in sorted(set(frame.left_image)|set(frame.right_image)):
        p=root/name
        if not p.is_file(): raise FileNotFoundError(p)
        h.update(f'{name}\t{p.stat().st_size}\n'.encode())
    return h.hexdigest()  # File names and sizes only; not a full pixel-content audit.


class Preprocessor:
    def __init__(self, config):
        self.config=config; self.clahe=None

    def __call__(self, image):
        rgb=np.asarray(image.convert('RGB'))
        mask=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)>self.config.crop_threshold
        if not mask.any(): raise ValueError('No visible area above crop threshold')
        yy,xx=np.where(mask);rgb=rgb[yy.min():yy.max()+1,xx.min():xx.max()+1]
        h,w=rgb.shape[:2];side=max(h,w);top=(side-h)//2;left=(side-w)//2
        rgb=cv2.copyMakeBorder(rgb,top,side-h-top,left,side-w-left,cv2.BORDER_CONSTANT,value=(0,0,0))
        if self.clahe is None: self.clahe=cv2.createCLAHE(clipLimit=3.0,tileGridSize=(8,8))
        lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB);lab[:,:,0]=self.clahe.apply(lab[:,:,0])
        rgb=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
        return Image.fromarray(rgb).resize((self.config.image_size,)*2,Image.Resampling.BILINEAR)


class Pairs(Dataset):
    def __init__(self, frame, root, config, training, cache_root=None):
        self.frame=frame.reset_index(drop=True);self.root=Path(root);self.config=config
        self.training=training;self.preprocess=Preprocessor(config)
        self.cache_root=Path(cache_root) if cache_root and config.cache else None

    def image(self,name):
        dest=self.cache_root/(hashlib.sha256(name.encode()).hexdigest()+'.png') if self.cache_root else None
        if dest and dest.exists():
            with Image.open(dest) as im: return im.convert('RGB')
        with Image.open(self.root/name) as im: result=self.preprocess(im)
        if dest:
            dest.parent.mkdir(parents=True,exist_ok=True)
            temp=dest.with_name(dest.stem+f'.{os.getpid()}.tmp')
            result.save(temp,format='PNG');os.replace(temp,dest)
        return result

    def __len__(self): return len(self.frame)

    def __getitem__(self,index):
        row=self.frame.iloc[index];left=self.image(row.left_image);right=self.image(row.right_image)
        if self.training:
            if random.random()<.5: left,right=TF.hflip(left),TF.hflip(right)
            angle=random.uniform(-15,15)
            left,right=[TF.rotate(im,angle,interpolation=TF.InterpolationMode.BILINEAR) for im in (left,right)]
            from torchvision.transforms import ColorJitter
            jitter=ColorJitter(.1,.1,.1,.02);left,right=jitter(left),jitter(right)
        def tensor(im): return TF.normalize(TF.to_tensor(im),[.485,.456,.406],[.229,.224,.225])
        return tensor(left),tensor(right),torch.tensor(row[LABELS].to_numpy(dtype=np.float32)),int(row.patient_id)


"""Shared two-way cross-attention on CNN spatial maps, before per-eye GAP.

This is a LEBER adaptation of standard multi-head Q/K/V attention, not a
reproduction of DualCrossAttnNet. Both directions use exactly the same module.
The block returns a pair of contextual maps; no lesion coordinates are used.
"""
import math
import torch
from torch import nn


class BilateralCrossAttention(nn.Module):
    def __init__(self, channels=2048, dimension=256, heads=4, residual_scale=0.1):
        super().__init__()
        if dimension <= 0 or heads <= 0 or dimension % heads:
            raise ValueError('CA dimension must be positive and divisible by heads')
        if not math.isfinite(residual_scale) or residual_scale <= 0:
            raise ValueError('CA residual scale must be finite and positive')
        self.channels = channels
        self.residual_scale = float(residual_scale)
        self.project = nn.Linear(channels, dimension)
        self.norm = nn.LayerNorm(dimension)
        self.attention = nn.MultiheadAttention(dimension, heads, dropout=0.0, batch_first=True)
        self.output = nn.Linear(dimension, channels)

    def forward(self, left, right, return_attention=False):
        if left.ndim != 4 or left.shape != right.shape or left.shape[1] != self.channels:
            raise ValueError('CA needs matching N x channels x H x W maps')
        batch, channels, height, width = left.shape
        # A 16x16 map becomes 256 spatial tokens, each initially 2048 channels.
        left_tokens = left.flatten(2).transpose(1,2)
        right_tokens = right.flatten(2).transpose(1,2)
        query_left = self.norm(self.project(left_tokens))
        query_right = self.norm(self.project(right_tokens))
        context_left, weight_left = self.attention(query_left, query_right, query_right,
            need_weights=return_attention, average_attn_weights=False)
        context_right, weight_right = self.attention(query_right, query_left, query_left,
            need_weights=return_attention, average_attn_weights=False)
        refined_left = left_tokens + self.residual_scale*self.output(context_left)
        refined_right = right_tokens + self.residual_scale*self.output(context_right)
        refined_left = refined_left.transpose(1,2).reshape(batch,channels,height,width)
        refined_right = refined_right.transpose(1,2).reshape(batch,channels,height,width)
        if return_attention:
            return refined_left, refined_right, weight_left, weight_right
        return refined_left, refined_right


class Model(nn.Module):
    def __init__(self,variant,pretrained=True,dropout=.3,use_cross_attention=True,ca_dimension=256,ca_heads=4,ca_residual_scale=.1):
        super().__init__();assert variant in VARIANTS;self.variant=variant
        self.encoder=resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.encoder.fc=nn.Identity()
        if variant=='A0': self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(4096,8))
        elif variant=='A1': self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(6144,8))
        else:
            self.mono=nn.Sequential(nn.Dropout(dropout),nn.Linear(2048,8))
            self.bilateral=nn.Sequential(nn.Dropout(dropout),nn.Linear(6144,8))
            if variant in ('A3','A4','B0','B1'):
                outputs=1 if variant=='A3' else 8
                self.router_mono=nn.Sequential(nn.Linear(2048,64),nn.ReLU(),nn.Linear(64,outputs))
                self.router_bilateral=nn.Sequential(nn.Linear(6144,64),nn.ReLU(),nn.Linear(64,outputs))
                if variant in ('B0', 'B1'):
                    # Only the final scoring layer is zero-initialized.
                    for router in (self.router_mono, self.router_bilateral):
                        nn.init.zeros_(router[-1].weight)
                        nn.init.zeros_(router[-1].bias)

        self.cross_attention = (BilateralCrossAttention(2048,ca_dimension,ca_heads,ca_residual_scale)
                                if use_cross_attention else None)

    def from_features(self,left,right,return_weights=False):
        left,right=left.float(),right.float()
        if self.variant=='A0': return self.head(torch.cat((left,right),dim=1))
        bilateral=torch.cat((left+right,(left-right).abs(),left*right),dim=1)
        if self.variant=='A1':
            if return_weights: raise ValueError('A1 has no routing weights')
            return self.head(bilateral)
        experts=torch.stack((self.mono(left),self.mono(right),self.bilateral(bilateral)),dim=1).float()
        if self.variant=='A2': weights=torch.full_like(experts,1/3)
        else:
            scores=torch.stack((self.router_mono(left),self.router_mono(right),self.router_bilateral(bilateral)),dim=1).float()
            weights=scores.softmax(dim=1).expand_as(experts)
            if self.variant == 'B1':
                mix = 0.5
                weights = (1.0 - mix) / experts.shape[1] + mix * weights
        logits=(experts*weights).sum(dim=1)
        return (logits,weights) if return_weights else logits

    def feature_map(self,image):
        encoder=self.encoder
        x=encoder.maxpool(encoder.relu(encoder.bn1(encoder.conv1(image))))
        return encoder.layer4(encoder.layer3(encoder.layer2(encoder.layer1(x))))

    def from_maps(self,left,right,return_weights=False):
        if self.cross_attention is not None:
            left,right=self.cross_attention(left,right)
        left=self.encoder.avgpool(left).flatten(1)
        right=self.encoder.avgpool(right).flatten(1)
        return self.from_features(left,right,return_weights)

    def forward(self,left,right,return_weights=False):
        return self.from_maps(self.feature_map(left),self.feature_map(right),return_weights)


"""Multilabel ASL, Ridnik et al. (ICCV 2021); mean over patient-label pairs.

Formula follows ASL asymmetric focusing and probability shifting. The mean
reduction retains the former BCE scale convention; the authors' reference
implementation uses a sum. Positive log probability uses logsigmoid for stable
gradients at extreme logits. No external implementation is imported at runtime.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4.0, gamma_pos=1.0, clip=0.05,
                 detach_focusing=True, eps=1e-8):
        super().__init__()
        if not all(math.isfinite(float(x)) for x in (gamma_neg, gamma_pos, clip, eps)):
            raise ValueError('ASL parameters must be finite')
        if gamma_neg < 0 or gamma_pos < 0 or not 0 <= clip < 1 or not 0 < eps < 1:
            raise ValueError('Invalid ASL gamma, clipping or epsilon')
        self.gamma_neg, self.gamma_pos = gamma_neg, gamma_pos
        self.clip, self.detach_focusing, self.eps = clip, detach_focusing, eps

    def forward(self, logits, targets):
        if logits.shape != targets.shape or logits.numel() == 0:
            raise ValueError('ASL needs matching nonempty logits and binary targets')
        # Float32 loss even when the network forward uses CUDA autocast.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            z, y = logits.float(), targets.to(device=logits.device, dtype=torch.float32)
            probability = z.sigmoid()
            negative = (1.0 - probability + self.clip).clamp(max=1.0)
            negative_log = (negative.clamp_min(self.eps).log() if self.clip > 0
                            else F.logsigmoid(-z))
            log_likelihood = y * F.logsigmoid(z) + (1.0 - y) * negative_log
            if self.gamma_neg > 0 or self.gamma_pos > 0:
                pt = y * probability + (1.0 - y) * negative
                gamma = y * self.gamma_pos + (1.0 - y) * self.gamma_neg
                if self.detach_focusing:
                    pt = pt.detach()
                focusing = (1.0 - pt).clamp_min(0.0).pow(gamma)
                log_likelihood = log_likelihood * focusing
            return -log_likelihood.mean()


def make_model(variant,pretrained,config):
    return Model(variant,pretrained,config.dropout,config.use_cross_attention,
                 config.ca_dimension,config.ca_heads,config.ca_residual_scale)


def measure(y,probability,threshold=.5):
    pred=probability>=threshold
    auc=[float(roc_auc_score(y[:,j],probability[:,j])) if len(np.unique(y[:,j]))==2 else None for j in range(8)]
    return dict(macro_f1=float(f1_score(y,pred,average='macro',zero_division=0)),
                micro_f1=float(f1_score(y,pred,average='micro',zero_division=0)),
                macro_auroc=float(np.mean(auc)) if all(v is not None for v in auc) else None,
                per_label_auroc=auc, per_label_f1=f1_score(y,pred,average=None,zero_division=0).tolist(),
                hamming_loss=float((pred!=y).mean()),subset_accuracy=float((pred==y).all(axis=1).mean()))


def thresholds(y,p):
    grid=np.linspace(.10,.90,41)
    return np.array([grid[np.argmax([f1_score(y[:,j],p[:,j]>=t,zero_division=0) for t in grid])] for j in range(8)])


def amp_context(device,enabled):
    return torch.autocast(device_type='cuda',dtype=torch.float16) if enabled and device.type=='cuda' else nullcontext()


@torch.no_grad()
def predict(model,loader,device,amp):
    model.eval();ys=[];ps=[];ids=[]
    for left,right,y,patient in loader:
        with amp_context(device,amp): z=model(left.to(device),right.to(device))
        assert torch.isfinite(z).all(), 'Non-finite evaluation logits'
        ys.append(y.numpy());ps.append(z.float().sigmoid().cpu().numpy());ids.append(patient.numpy())
    return np.concatenate(ys),np.concatenate(ps),np.concatenate(ids)


def signature_for(config,variant,manifest,images_identity):
    scientific=dict(loss_reduction='mean_patient_label_pairs',sampling_scope='training patients only; all original patients retained each epoch',fracal_applied=False,protocol=PROTOCOL,config=asdict(config),variant=variant,manifest_sha256=sha256(manifest),
        images_inventory_sha256=images_identity,inventory_scope='file paths and sizes; not pixel hashes',
        runtime_sha256=sha256(Path(__file__)),labels=LABELS,development='original training 3500 only; iterative multilabel CV5 seed42',holdout='original off_site 500 and on_site 1000 evaluated separately; ensemble mean probabilities; threshold 0.5')
    return hashlib.sha256(json.dumps(scientific,sort_keys=True).encode()).hexdigest(),scientific


"""Patient-level RFS (Gupta et al., CVPR 2019, Appendix B.2).

Every patient occurs at least once per epoch. Fractional repeats use stochastic
rounding, then all indices are shuffled. Epoch seeds do not depend on the model,
global RNG, DataLoader worker RNG, or the number of head parameters.
"""
import hashlib
import math
import numpy as np
import torch
from torch.utils.data import Sampler


class PatientRepeatFactorSampler(Sampler):
    def __init__(self, targets, threshold=0.10, seed=42):
        y = (targets.detach().to(dtype=torch.float64,device='cpu').clone()
             if torch.is_tensor(targets) else
             torch.from_numpy(np.array(targets,dtype=np.float64,copy=True)))
        if y.ndim != 2 or not len(y) or not torch.isin(y, torch.tensor([0.,1.],dtype=y.dtype)).all():
            raise ValueError('RFS needs a nonempty patient-by-label binary matrix')
        if not math.isfinite(threshold) or not 0 < threshold <= 1:
            raise ValueError('RFS threshold must be in (0, 1]')
        if not (y.sum(0)>0).all() or not (y.sum(1)>0).all():
            raise ValueError('RFS requires positive training support for every label and patient')
        self.targets = y
        self.frequencies = y.mean(0)
        self.class_repeats = (threshold/self.frequencies).sqrt().clamp_min(1.)
        self.patient_repeats = torch.where(y.bool(),self.class_repeats,1.).max(1).values
        self.threshold, self.seed, self.epoch = threshold, int(seed), 0
        self._indices = None

    def set_epoch(self, epoch):
        if epoch < 0: raise ValueError('Epoch must be nonnegative')
        self.epoch = int(epoch)
        self._indices = None

    def indices(self):
        if self._indices is None:
            generator = torch.Generator().manual_seed(self.seed + 20000 + self.epoch)
            whole = self.patient_repeats.floor().long()
            extra = (torch.rand(len(whole),generator=generator,dtype=torch.float64)
                     < self.patient_repeats-whole).long()
            indices = torch.repeat_interleave(torch.arange(len(whole)),whole+extra)
            self._indices = indices[torch.randperm(len(indices),generator=generator)]
        return self._indices

    def __iter__(self): return iter(self.indices().tolist())

    def __len__(self): return len(self.indices())

    def description(self):
        return dict(method='patient_level_repeat_factor_sampling',threshold=self.threshold,
                    seed=self.seed,epoch_seed_rule='seed + 20000 + zero_based_epoch',
                    original_patients=len(self.targets),
                    positive_counts=self.targets.sum(0).long().tolist(),
                    label_frequencies=self.frequencies.tolist(),
                    class_repeat_factors=self.class_repeats.tolist(),
                    expected_epoch_patients=float(self.patient_repeats.sum()),
                    expected_sampled_label_prevalence=(
                        (self.patient_repeats[:,None]*self.targets).sum(0)/self.patient_repeats.sum()).tolist(),
                    minimum_patient_repeat=float(self.patient_repeats.min()),
                    maximum_patient_repeat=float(self.patient_repeats.max()),
                    rounding='floor plus Bernoulli fractional repeat, then random permutation')

    def epoch_summary(self):
        indices = self.indices()
        return dict(epoch=self.epoch+1,patients_drawn=len(indices),
                    unique_patients=int(indices.unique().numel()),
                    positive_exposures=self.targets[indices].sum(0).long().tolist(),
                    index_sha256=hashlib.sha256(indices.numpy().tobytes()).hexdigest())


def make_loader(frame,root,config,training,cache,generator):
    if config.sampling_method != 'patient_rfs': raise ValueError('Locked protocol requires patient RFS')
    sampler = (PatientRepeatFactorSampler(frame[LABELS].to_numpy(), config.rfs_threshold,
                                         generator.initial_seed()) if training else None)
    return DataLoader(Pairs(frame,root,config,training,cache),batch_size=config.batch_size,
        shuffle=False,sampler=sampler,num_workers=config.workers,pin_memory=torch.cuda.is_available(),
        worker_init_fn=worker_seed,generator=generator,persistent_workers=False)


def check_identity(directory,signature,scientific):
    path=directory/'run_config.json'
    if path.exists():
        assert json.loads(path.read_text())['signature']==signature, 'Run differs in code/config/data; use a new output folder'
    else: atomic_json(path,dict(signature=signature,scientific=scientific))


def validate_completed(directory,signature):
    required={'best.pt','metrics.json','patient_split.json','validation_predictions.npz','sampling.json'}
    status_path=directory/'status.json'
    assert status_path.is_file(), f'Missing fold status: {directory}'
    status=json.loads(status_path.read_text())
    assert status['state']=='complete', 'Complete all five training folds before holdout evaluation'
    config=json.loads((directory/'run_config.json').read_text())
    assert config['signature']==signature, 'Fold differs in code/config/data'
    assert set(status.get('hashes',{}))==required, 'Missing completed artifact hashes'
    for name,digest in status['hashes'].items():
        assert (directory/name).is_file(), f'Incomplete run: {name}'
        assert sha256(directory/name)==digest, f'Completed artifact changed or was incompletely uploaded: {name}'
    assert json.loads((directory/'metrics.json').read_text())['signature']==signature


def train_fold(frame,root,out,config,variant,fold,signature,scientific,cache,device):
    directory=out/variant/f'fold_{fold}';directory.mkdir(parents=True,exist_ok=True)
    check_identity(directory,signature,scientific)
    if (directory/'status.json').exists() and json.loads((directory/'status.json').read_text())['state']=='complete':
        validate_completed(directory,signature)
        print(f'{variant} fold {fold}: already complete',flush=True);return True
    train,val,_=split_frames(frame,fold)
    split=dict(train=train.patient_id.tolist(),validation=val.patient_id.tolist())
    if (directory/'patient_split.json').exists(): assert json.loads((directory/'patient_split.json').read_text())==split
    atomic_json(directory/'patient_split.json',split)
    seed_all(config.seed+fold)
    last=directory/'last.pt'
    model=make_model(variant,config.pretrained and not last.exists(),config).to(device)
    # Keep loader RNG independent of the number of randomly initialized head parameters.
    seed_all(config.seed+fold+1000)
    generator=torch.Generator().manual_seed(config.seed+fold)
    valgen=torch.Generator().manual_seed(config.seed+fold+10000)
    trainloader=make_loader(train,root,config,True,cache,generator)
    valloader=make_loader(val,root,config,False,cache,valgen)
    atomic_json(directory/'sampling.json',trainloader.sampler.description())
    optimizer=torch.optim.AdamW(model.parameters(),lr=config.learning_rate,weight_decay=config.weight_decay)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer,mode='max',factor=.5,patience=3,min_lr=1e-6)
    scaler=torch.amp.GradScaler('cuda',enabled=config.amp and device.type=='cuda')
    if config.loss_name != 'asl': raise ValueError('This isolated runner requires ASL')
    criterion=AsymmetricLoss(config.asl_gamma_neg,config.asl_gamma_pos,
                             config.asl_clip,config.asl_detach_focusing)
    history=[];best=-1.;best_epoch=0;stale=0;start=0;best_state=None
    if last.exists():
        saved=torch.load(last,map_location='cpu',weights_only=False)
        assert saved['signature']==signature
        assert saved['torch']==torch.__version__, 'Resume requires the same torch version'
        model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler']);scaler.load_state_dict(saved['scaler'])
        history=saved['history'];best=saved['best'];best_epoch=saved['best_epoch'];stale=saved['stale'];start=saved['next_epoch']
        best_state=saved['best_model']
        # Restore a coherent best checkpoint if upload/interruption split the two saves.
        atomic_save(directory/'best.pt',dict(model=best_state,signature=signature,epoch=best_epoch))
        restore_rng(saved['rng'],generator);del saved
        print(f'Resuming {variant} fold {fold} at epoch {start+1}',flush=True)
    for epoch in range(start,config.max_epochs):
        if stale>=config.patience:break
        trainloader.sampler.set_epoch(epoch)
        begin=time.monotonic();model.train();total=0.;count=0;skipped_amp_steps=0
        for batch,(left,right,target,_) in enumerate(trainloader):
            optimizer.zero_grad(set_to_none=True)
            with amp_context(device,config.amp): logits=model(left.to(device),right.to(device))
            loss=criterion(logits,target.to(device))
            if not torch.isfinite(loss):raise FloatingPointError('Non-finite ASL')
            scaler.scale(loss).backward();scaler.unscale_(optimizer)
            # Let GradScaler skip overflowing FP16 updates and lower its scale.
            # Raising before scaler.step would prevent its normal recovery.
            nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=not scaler.is_enabled())
            old_scale=scaler.get_scale()
            scaler.step(optimizer);scaler.update()
            skipped_amp_steps+=int(scaler.is_enabled() and scaler.get_scale()<old_scale)
            total+=loss.item()*len(target);count+=len(target)
            if batch%40==0:print(f'{variant} fold {fold} epoch {epoch+1} batch {batch+1}/{len(trainloader)}',flush=True)
        y,p,_=predict(model,valloader,device,config.amp)
        score=measure(y,p)['macro_f1'];scheduler.step(score)
        if score>best:
            best=score;best_epoch=epoch+1;stale=0
            best_state={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            atomic_save(directory/'best.pt',dict(model=best_state,signature=signature,epoch=best_epoch))
        else:stale+=1
        record=dict(epoch=epoch+1,train_loss=total/count,val_macro_f1_fixed_05=score,
                    best_macro_f1=best,lr=optimizer.param_groups[0]['lr'],skipped_amp_steps=skipped_amp_steps,
                    seconds=time.monotonic()-begin)
        record['sampling']=trainloader.sampler.epoch_summary()
        history.append(record)
        atomic_save(last,dict(signature=signature,torch=torch.__version__,model=model.state_dict(),
            optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
            history=history,best=best,best_model=best_state,best_epoch=best_epoch,stale=stale,next_epoch=epoch+1,rng=rng_state(generator)))
        atomic_json(directory/'history.json',history)
        atomic_json(directory/'status.json',dict(state='training',epochs_completed=epoch+1))
        print(json.dumps(record),flush=True)
    # If the last epoch was already completed before interruption, infer without retraining.
    model.load_state_dict(torch.load(directory/'best.pt',map_location=device,weights_only=False)['model'])
    y,p,ids=predict(model,valloader,device,config.amp);t=thresholds(y,p)
    np.savez_compressed(directory/'validation_predictions.npz',patient_id=ids,y_true=y,y_probability=p,thresholds=t)
    result=dict(variant=variant,fold=fold,best_epoch=best_epoch,epochs_completed=len(history),
        fixed_05=measure(y,p),tuned_in_sample=measure(y,p,t),thresholds=t.tolist(),
        epoch_hours=sum(r['seconds'] for r in history)/3600,signature=signature)
    atomic_json(directory/'metrics.json',result)
    # Swapping is expected for A2/A3/A4 in eval; A0 intentionally preserves eye order.
    left,right,_,_=next(iter(valloader))
    with torch.no_grad(),amp_context(device,config.amp):
        a=model(left.to(device),right.to(device)).float().sigmoid()
        b=model(right.to(device),left.to(device)).float().sigmoid()
    atomic_json(directory/'swap_audit.json',dict(max_probability_difference=float((a-b).abs().max()),
        expected_invariant=variant!='A0',scope='first validation batch; numerical diagnostic'))
    atomic_json(directory/'status.json',dict(state='complete',best_epoch=best_epoch,
        hashes={n:sha256(directory/n) for n in ['best.pt','metrics.json','validation_predictions.npz','patient_split.json','sampling.json']}))
    return True


def import_previous(previous,out,variant):
    if not previous:return
    previous=Path(previous)
    source=previous/variant if (previous/variant).is_dir() else previous
    assert source.is_dir() and source.name==variant, 'Previous output must point to the protocol root or selected variant'
    destination=out/variant
    if destination.exists() and any(destination.iterdir()):
        print('Existing working output retained; previous input not overlaid.',flush=True);return
    out.mkdir(parents=True,exist_ok=True)
    # Publish the destination only after the entire copy has succeeded. An interrupted
    # copy must not be mistaken for usable existing output on the next attempt.
    with tempfile.TemporaryDirectory(prefix=f'.{variant}_import_',dir=out) as temporary:
        staging=Path(temporary)
        assert staging.resolve().is_relative_to(out.resolve())
        payload=staging/variant
        shutil.copytree(source,payload)
        if destination.exists():destination.rmdir()  # Empty directory only.
        os.replace(payload,destination)


def summarize(out,variant):
    records=[]
    for fold in range(5):
        p=out/variant/f'fold_{fold}'
        if (p/'status.json').exists() and json.loads((p/'status.json').read_text())['state']=='complete':
            r=json.loads((p/'metrics.json').read_text())
            records.append(dict(fold=fold,best_epoch=r['best_epoch'],macro_f1_fixed_05=r['fixed_05']['macro_f1'],
                macro_f1_tuned_in_sample=r['tuned_in_sample']['macro_f1'],epoch_hours=r['epoch_hours']))
    if records:
        pd.DataFrame(records).to_csv(out/variant/'cv_validation_per_fold.csv',index=False)
        atomic_json(out/variant/'cv_summary.json',dict(completed_folds=len(records),
            mean_macro_f1_fixed_05=float(np.mean([r['macro_f1_fixed_05'] for r in records])),
            sample_sd=float(np.std([r['macro_f1_fixed_05'] for r in records],ddof=1)) if len(records)>1 else None,
            scope='development scores; validation selected checkpoint; not independent test estimates'))
    return records


def evaluate_holdout(frame,root,out,config,variant,signature,cache,device):
    # Validate all artifacts before reading any test images.
    for fold in range(5):
        directory=out/variant/f'fold_{fold}'
        validate_completed(directory,signature)
        train,val,_=split_frames(frame,fold)
        assert json.loads((directory/'patient_split.json').read_text())==dict(
            train=train.patient_id.tolist(),validation=val.patient_id.tolist())
    results={}
    for subset,stem in [('off_site','offsite'),('on_site','onsite')]:
        test=frame.loc[frame.subset.eq(subset)]
        assert len(test)>0
        loader=make_loader(test,root,config,False,cache,torch.Generator().manual_seed(config.seed))
        predictions=[];reference=None;targets=None
        for fold in range(5):
            checkpoint=torch.load(out/variant/f'fold_{fold}'/'best.pt',map_location='cpu',weights_only=False)
            assert checkpoint['signature']==signature
            model=make_model(variant,False,config).to(device)
            model.load_state_dict(checkpoint['model'])
            y,p,ids=predict(model,loader,device,config.amp)
            if reference is None:reference=ids;targets=y
            assert np.array_equal(reference,ids) and np.array_equal(targets,y)
            predictions.append(p)
            del model
            if device.type=='cuda':torch.cuda.empty_cache()
        assert set(reference.tolist())==set(test.patient_id.tolist())
        ensemble=np.mean(predictions,axis=0)
        dest=out/variant/'holdout'/subset
        dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/f'{stem}_predictions.npz',patient_id=reference,y_true=targets,
                            fold_probabilities=np.stack(predictions),ensemble_probability=ensemble)
        result=dict(variant=variant,subset=subset,patients=len(test),threshold=.5,
                    ensemble_rule='mean probabilities of all five folds',metrics=measure(targets,ensemble),
                    fold_metrics=[measure(targets,p) for p in predictions],signature=signature,
                    caveat='fixed official test patients reused across checkpoints; not five independent tests; historical on-site-informed development')
        atomic_json(dest/f'{stem}_metrics.json',result)
        results[subset]=result
        print(json.dumps(result,indent=2))
    return results


def run(manifest,root,out,config,variant,folds,phase,previous=None):
    assert variant in VARIANTS and phase in ('train','test')
    assert folds and len(set(folds))==len(folds) and set(folds)<={0,1,2,3,4}
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda':raise RuntimeError('Enable Kaggle GPU; CPU is only for local verification')
    cv2.setNumThreads(0);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    import_previous(previous,out,variant)
    frame=read_manifest(manifest);root=find_images(frame,root)
    identity=inventory(frame,root);signature,scientific=signature_for(config,variant,manifest,identity)
    cache=Path('/kaggle/temp/leber_cv5_preprocessed')/hashlib.sha256(json.dumps(
        dict(images=identity,size=config.image_size,crop=config.crop_threshold,clahe=[3.0,8,8],
             code=sha256(Path(__file__))),sort_keys=True).encode()).hexdigest()[:20]
    atomic_json(out/variant/'environment.json',dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        precision='AMP fp16' if config.amp else 'fp32',manifest_sha256=sha256(manifest)))
    if phase=='test':
        evaluate_holdout(frame,root,out,config,variant,signature,cache,device);return
    for fold in folds:
        train_fold(frame,root,out,config,variant,fold,signature,scientific,cache,device)
        print(pd.DataFrame(summarize(out,variant)).to_string(index=False),flush=True)
        if device.type=='cuda':torch.cuda.empty_cache()


"""Post-training analysis, embedded in every standalone notebook by the builder.

LayerCAM: Jiang et al., TIP 2021, https://mmcheng.net/layercam/ .
Uses spatial positive gradients (no spatial gradient averaging as in Grad-CAM).
All filesystem helpers, model/data classes and imports come from the runtime.
"""


def paired_details(model,left,right):
    """Exact model path with access to contextual features and routing weights."""
    if model.cross_attention is not None:
        left,right=model.cross_attention(left,right)
    pooled_left=model.encoder.avgpool(left).flatten(1)
    pooled_right=model.encoder.avgpool(right).flatten(1)
    if model.variant in ('A0','A1'):
        logits=model.from_features(pooled_left,pooled_right)
        weights=None
    else:
        logits,weights=model.from_features(pooled_left,pooled_right,return_weights=True)
    return logits,weights,left,right


def swap_audit_full(model,loader,device,amp,variant,fold,subset,destination,signature):
    """Evaluate both eye orders for every patient in the given evaluation group."""
    destination=Path(destination);destination.mkdir(parents=True,exist_ok=True)
    model.eval();rows=[];native=[];swapped=[];targets=[];patient_ids=[]
    probability_atol=1e-5;internal_atol=1e-5;internal_rtol=1e-4
    with torch.no_grad():
        for batch,(left,right,y,ids) in enumerate(loader):
            with amp_context(device,amp):
                # Shared deterministic encoder: cache each eye map once. This
                # equals the two full forward calls in eval, verified separately.
                left_map=model.feature_map(left.to(device))
                right_map=model.feature_map(right.to(device))
                z,w,cl,cr=paired_details(model,left_map,right_map)
                zs,ws,sl,sr=paired_details(model,right_map,left_map)
            assert torch.isfinite(z).all() and torch.isfinite(zs).all()
            p=z.float().sigmoid().cpu().numpy();q=zs.float().sigmoid().cpu().numpy()
            context_diff=torch.maximum((cl.float()-sr.float()).abs().flatten(1).amax(1),
                                       (cr.float()-sl.float()).abs().flatten(1).amax(1))
            context_ok=(torch.isclose(cl.float(),sr.float(),atol=internal_atol,rtol=internal_rtol).flatten(1).all(1)
                        & torch.isclose(cr.float(),sl.float(),atol=internal_atol,rtol=internal_rtol).flatten(1).all(1))
            if w is not None:
                expected=w[:,[1,0,2],:]
                assert torch.isfinite(w).all() and torch.isfinite(ws).all()
                weight_diff=(expected-ws).abs().flatten(1).amax(1).cpu().numpy()
                weight_ok=torch.isclose(expected,ws,atol=internal_atol,rtol=internal_rtol).flatten(1).all(1).cpu().numpy()
            else:weight_diff=weight_ok=None
            for i,patient in enumerate(ids.tolist()):
                row=dict(patient_id=int(patient),fold=fold,subset=subset,
                         max_probability_difference=float(np.abs(p[i]-q[i]).max()),
                         flipped_labels=int(((p[i]>=.5)!=(q[i]>=.5)).sum()),
                         within_probability_tolerance=bool(np.abs(p[i]-q[i]).max()<=probability_atol),
                         contextual_map_max_difference=float(context_diff[i]),
                         contextual_maps_equivariant=bool(context_ok[i]))
                if w is not None:
                    row.update(routing_weight_max_difference=float(weight_diff[i]),
                               routing_weights_equivariant=bool(weight_ok[i]))
                for j,label in enumerate(LABELS):
                    row.update({f'{label}_probability':float(p[i,j]),f'{label}_swapped':float(q[i,j]),
                                f'{label}_absolute_difference':float(abs(p[i,j]-q[i,j])),
                                f'{label}_decision_flipped':bool((p[i,j]>=.5)!=(q[i,j]>=.5))})
                rows.append(row)
            native.append(p);swapped.append(q);targets.append(y.numpy());patient_ids.extend(ids.tolist())
            if batch%40==0:print(f'Swap audit {variant} fold {fold} {subset}: batch {batch+1}/{len(loader)}',flush=True)
    assert len(rows)>0 and len(patient_ids)==len(set(patient_ids))
    p=np.concatenate(native);q=np.concatenate(swapped);y=np.concatenate(targets)
    differences=np.abs(p-q)
    summary=dict(signature=signature,variant=variant,fold=fold,subset=subset,patients=len(rows),
        expected_output_invariant=variant!='A0',probability_atol=probability_atol,
        contextual_ca_check_applicable=model.cross_attention is not None,
        internal_atol=internal_atol,internal_rtol=internal_rtol,
        max_probability_difference=float(differences.max()),mean_probability_difference=float(differences.mean()),
        patients_exceeding_tolerance=int((differences.max(1)>probability_atol).sum()),
        patients_with_decision_flip=int((((p>=.5)!=(q>=.5)).any(1)).sum()),
        flipped_patient_label_decisions=int(((p>=.5)!=(q>=.5)).sum()),
        contextual_map_failures=sum(not r['contextual_maps_equivariant'] for r in rows),
        routing_weight_failures=sum(not r['routing_weights_equivariant'] for r in rows) if model.variant not in ('A0','A1') else None,
        metrics_original=measure(y,p),metrics_swapped=measure(y,q),
        note='Numerical evaluation evidence, not a formal proof. A0 is order-sensitive by design; threshold flips near 0.5 are counted even within tolerance.')
    pd.DataFrame(rows).to_csv(destination/'patients.csv',index=False)
    np.savez_compressed(destination/'predictions.npz',patient_id=np.asarray(patient_ids),y_true=y,
                        probability=p,swapped_probability=q)
    atomic_json(destination/'summary.json',summary)
    return summary


def normalize_cam(cam):
    cam=np.asarray(cam,dtype=np.float32)
    if not np.isfinite(cam).all():raise FloatingPointError('Non-finite LayerCAM')
    cam=np.maximum(cam,0)
    maximum=float(cam.max())
    return cam/maximum if maximum>0 else np.zeros_like(cam)


def layercam_pair(model,left,right,label_index):
    """FP32 LayerCAM for the patient logit, with separate shared-layer calls.

    Captures layer3 and layer4 for left then right, retaining both autograd paths
    through cross-attention. Does not replace the MHA kernel or mutate weights.
    """
    assert left.shape[0]==right.shape[0]==1
    model.eval();captures={'layer3':[],'layer4':[]};handles=[]
    def hook(name):
        def capture(module,args,output):captures[name].append(output)
        return capture
    try:
        for name in captures:handles.append(getattr(model.encoder,name).register_forward_hook(hook(name)))
        with torch.enable_grad(),torch.autocast(device_type=left.device.type,enabled=False):
            logits=model(left.float(),right.float())
            assert torch.isfinite(logits).all()
            assert all(len(values)==2 for values in captures.values()), 'Expected left/right calls of shared encoder'
            activations=[captures[name][side] for name in captures for side in (0,1)]
            gradients=torch.autograd.grad(logits[0,label_index],activations,allow_unused=False)
            raw={};resized={'left':[],'right':[]};size=left.shape[-2:]
            for (name,side),activation,gradient in zip(
                [(n,s) for n in captures for s in ('left','right')],activations,gradients):
                # LayerCAM: ReLU(sum_k A_k * ReLU(d logit / d A_k))).
                cam=(activation*gradient.clamp(min=0)).sum(1).clamp(min=0)[0].detach().cpu().numpy()
                raw[f'{name}_{side}']=cam
                up=cv2.resize(normalize_cam(cam),(size[1],size[0]),interpolation=cv2.INTER_LINEAR)
                resized[side].append(up)
            fused={side:normalize_cam(np.mean(values,axis=0)) for side,values in resized.items()}
            probability=logits.detach().float().sigmoid().cpu().numpy()[0]
        return raw,fused,probability
    finally:
        for handle in handles:handle.remove()


def layercam_cases(frame,positive_per_label=2,negative_per_label=1):
    """Same manifest-only selection for all architectures, independent of scores."""
    assert positive_per_label>=0 and negative_per_label>=0 and positive_per_label+negative_per_label>0
    rows=[]
    for subset in ('off_site','on_site'):
        group=frame.loc[frame.subset.eq(subset)].sort_values('patient_id')
        for label in LABELS:
            for target,count in ((1,positive_per_label),(0,negative_per_label)):
                for row in group.loc[group[label].eq(target)].head(count).itertuples():
                    rows.append(dict(patient_id=int(row.patient_id),subset=subset,label=label,target=target))
    return pd.DataFrame(rows)


def save_cam_panel(left,right,maps,path,title):
    """Input/overlay panels in preprocessed coordinates; not raw-image coordinates."""
    from PIL import ImageDraw
    mean=torch.tensor([.485,.456,.406])[:,None,None]
    std=torch.tensor([.229,.224,.225])[:,None,None]
    images=[]
    for tensor,side in ((left,'left'),(right,'right')):
        rgb=((tensor.detach().cpu()*std+mean).clamp(0,1).permute(1,2,0).numpy()*255).astype(np.uint8)
        heat=cv2.cvtColor(cv2.applyColorMap((maps[side]*255).astype(np.uint8),cv2.COLORMAP_JET),cv2.COLOR_BGR2RGB)
        overlay=np.round(.6*rgb+.4*heat).astype(np.uint8)
        # An empty CAM is no positive evidence, not a blue highlighted region.
        if not np.any(maps[side]):overlay=rgb.copy()
        images.extend([Image.fromarray(rgb),Image.fromarray(overlay)])
    width,height=images[0].size
    panel=Image.new('RGB',(2*width,2*height+66),'white')
    for i,im in enumerate(images):panel.paste(im,((i%2)*width,36+(i//2)*height))
    draw=ImageDraw.Draw(panel);draw.text((8,6),title,fill='black')
    draw.text((8,2*height+42),'Left eye: top; right eye: bottom. Input | LayerCAM. Each eye normalized separately.',fill='black')
    panel.save(path)


def run_posthoc(manifest,root,out,config,variant,previous=None,positive_per_label=2,negative_per_label=1):
    """Full OOF/test swap audit and sampled LayerCAM after both official tests.

    Each completed audit group/CAM case is reusable after interruption. Outputs
    are for analysis only and never feed back into training/model selection.
    """
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda':raise RuntimeError('Use GPU for full post-training analysis; CPU is for synthetic checks')
    out=Path(out);import_previous(previous,out,variant)
    frame=read_manifest(manifest);root=find_images(frame,root)
    identity=inventory(frame,root);signature,_=signature_for(config,variant,manifest,identity)
    # Match the existing preprocessing cache identity; do not change transforms.
    cache=Path('/kaggle/temp/leber_cv5_preprocessed')/hashlib.sha256(json.dumps(
        dict(images=identity,size=config.image_size,crop=config.crop_threshold,clahe=[3.0,8,8],
             code=sha256(Path(__file__))),sort_keys=True).encode()).hexdigest()[:20]
    return posthoc_pipeline(frame,root,out,config,variant,signature,cache,device,
                            positive_per_label,negative_per_label)


def posthoc_pipeline(frame,root,out,config,variant,signature,cache,device,
                     positive_per_label=2,negative_per_label=1):
    """Analysis engine; CPU entry point is reserved for small synthetic checks."""
    out=Path(out)
    for fold in range(5):validate_completed(out/variant/f'fold_{fold}',signature)
    for subset,stem in [('off_site','offsite'),('on_site','onsite')]:
        path=out/variant/'holdout'/subset/f'{stem}_metrics.json'
        assert path.exists(), 'Finish testing both subsets before post-training analysis'
        result=json.loads(path.read_text())
        assert result['signature']==signature and result['subset']==subset
        assert result['patients']==int(frame.subset.eq(subset).sum())
        with np.load(path.with_name(f'{stem}_predictions.npz'),allow_pickle=False) as saved:
            expected=frame.loc[frame.subset.eq(subset)]
            np.testing.assert_array_equal(saved['patient_id'],expected.patient_id.to_numpy())
            np.testing.assert_array_equal(saved['y_true'],expected[LABELS].to_numpy())
    analysis=out/variant/'posthoc';analysis.mkdir(parents=True,exist_ok=True)
    atomic_json(analysis/'status.json',dict(state='running',signature=signature,
        positive_per_label=positive_per_label,negative_per_label=negative_per_label))
    for fold in range(5):
        checkpoint=torch.load(out/variant/f'fold_{fold}'/'best.pt',map_location='cpu',weights_only=False)
        assert checkpoint['signature']==signature
        model=make_model(variant,False,config).to(device);model.load_state_dict(checkpoint['model']);model.eval()
        _,validation,_=split_frames(frame,fold)
        for subset,group in [('validation_oof',validation)]+[(s,frame.loc[frame.subset.eq(s)]) for s in ('off_site','on_site')]:
            dest=analysis/'swap'/f'fold_{fold}'/subset
            if (dest/'summary.json').exists():
                prior=json.loads((dest/'summary.json').read_text())
                assert prior['signature']==signature
                with np.load(dest/'predictions.npz',allow_pickle=False) as saved:
                    np.testing.assert_array_equal(saved['patient_id'],group.patient_id.to_numpy())
                assert (dest/'patients.csv').exists()
                print(f'Swap audit already complete: fold {fold} {subset}',flush=True)
                continue
            loader=make_loader(group,root,config,False,cache,torch.Generator().manual_seed(config.seed))
            swap_audit_full(model,loader,device,config.amp,variant,fold,subset,dest,signature)
        del model
        torch.cuda.empty_cache()
    # Full validation: each of 3,500 patients audited only with its OOF checkpoint.
    tables=[pd.read_csv(analysis/'swap'/f'fold_{fold}'/'validation_oof'/'patients.csv') for fold in range(5)]
    oof=pd.concat(tables).sort_values('patient_id')
    assert len(oof)==oof.patient_id.nunique()==int(frame.subset.eq('training').sum())
    oof.to_csv(analysis/'swap'/'validation_oof_all_patients.csv',index=False)
    summaries={'validation_oof':dict(patients=len(oof),max_probability_difference=float(oof.max_probability_difference.max()),
        patients_exceeding_tolerance=int((oof.max_probability_difference>1e-5).sum()),
        flipped_patient_label_decisions=int(oof.flipped_labels.sum()))}
    for subset in ('off_site','on_site'):
        data=[]
        for fold in range(5):
            with np.load(analysis/'swap'/f'fold_{fold}'/subset/'predictions.npz',allow_pickle=False) as saved:
                data.append({k:saved[k].copy() for k in saved.files})
        for d in data[1:]:
            np.testing.assert_array_equal(data[0]['patient_id'],d['patient_id'])
            np.testing.assert_array_equal(data[0]['y_true'],d['y_true'])
        p=np.mean([d['probability'] for d in data],axis=0);q=np.mean([d['swapped_probability'] for d in data],axis=0)
        diff=np.abs(p-q);flips=(p>=.5)!=(q>=.5)
        table=pd.DataFrame({'patient_id':data[0]['patient_id'],'max_probability_difference':diff.max(1),
                            'flipped_labels':flips.sum(1)})
        for j,label in enumerate(LABELS):
            table[f'{label}_probability']=p[:,j];table[f'{label}_swapped']=q[:,j]
            table[f'{label}_absolute_difference']=diff[:,j];table[f'{label}_decision_flipped']=flips[:,j]
        table.to_csv(analysis/'swap'/f'{subset}_ensemble_patients.csv',index=False)
        summaries[subset]=dict(patients=len(p),max_probability_difference=float(diff.max()),
            patients_exceeding_tolerance=int((diff.max(1)>1e-5).sum()),flipped_patient_label_decisions=int(flips.sum()),
            metrics_original=measure(data[0]['y_true'],p),metrics_swapped=measure(data[0]['y_true'],q))
    atomic_json(analysis/'swap'/'summary.json',dict(signature=signature,expected_output_invariant=variant!='A0',
        probability_atol=1e-5,precision='AMP fp16' if config.amp else 'FP32',groups=summaries))
    cases=layercam_cases(frame,positive_per_label,negative_per_label)
    camroot=analysis/'layercam';camroot.mkdir(parents=True,exist_ok=True)
    cases.to_csv(camroot/'selection.csv',index=False)
    dataset=Pairs(frame,root,config,False,cache)
    lookup={int(p):i for i,p in enumerate(frame.patient_id)}
    # One checkpoint on GPU at a time; each patient-label case is a resumable unit.
    for fold in range(5):
        checkpoint=torch.load(out/variant/f'fold_{fold}'/'best.pt',map_location='cpu',weights_only=False)
        assert checkpoint['signature']==signature
        model=make_model(variant,False,config).float().to(device);model.load_state_dict(checkpoint['model']);model.eval()
        for case in cases.itertuples(index=False):
            dest=camroot/case.subset/f'patient_{case.patient_id}_{case.label}'/f'fold_{fold}'
            dest.mkdir(parents=True,exist_ok=True)
            if (dest/'metadata.json').exists():
                meta=json.loads((dest/'metadata.json').read_text())
                assert meta['signature']==signature
                assert (dest/'maps.npz').exists() and (dest/'overlay.png').exists()
                continue
            left,right,_,_=dataset[lookup[case.patient_id]]
            raw,maps,probability=layercam_pair(model,left[None].to(device),right[None].to(device),LABELS.index(case.label))
            np.savez_compressed(dest/'maps.npz',**raw,fused_left=maps['left'],fused_right=maps['right'])
            save_cam_panel(left,right,maps,dest/'overlay.png',
                f'Patient {case.patient_id} | {case.label} true={case.target} | fold {fold} p={probability[LABELS.index(case.label)]:.4f}')
            atomic_json(dest/'metadata.json',dict(signature=signature,patient_id=case.patient_id,label=case.label,
                target=case.target,fold=fold,subset=case.subset,probability=probability.tolist(),precision='FP32',
                target_score='patient pre-sigmoid logit; both eyes influence target through full network',
                layers=['encoder.layer3','encoder.layer4'],
                fusion='normalize each layer by positive maximum; bilinear upsample; mean; normalize again separately per eye',
                empty_maps={key:bool(not np.any(value)) for key,value in maps.items()},
                note='Coordinates of cropped/padded/CLAHE/resized inputs; no inverse mapping to raw images; no lesion-location ground truth'))
            print(f'LayerCAM {variant} fold {fold} {case.subset} patient {case.patient_id} {case.label}',flush=True)
        del model
        torch.cuda.empty_cache()
    for case in cases.itertuples(index=False):
        dest=camroot/case.subset/f'patient_{case.patient_id}_{case.label}'
        averages={'left':[],'right':[]}
        for fold in range(5):
            with np.load(dest/f'fold_{fold}'/'maps.npz',allow_pickle=False) as saved:
                for side in averages:averages[side].append(saved[f'fused_{side}'])
        maps={side:np.mean(values,axis=0) for side,values in averages.items()}
        left,right,_,_=dataset[lookup[case.patient_id]]
        np.savez_compressed(dest/'mean_checkpoint_maps.npz',**maps)
        save_cam_panel(left,right,maps,dest/'mean_checkpoint_overlay.png',
                       f'Patient {case.patient_id} | {case.label} true={case.target} | mean of 5 checkpoint CAMs')
    atomic_json(camroot/'summary.json',dict(signature=signature,cases=len(cases),checkpoints_per_case=5,
        selection='first patient IDs in each official subset, label and positive/negative stratum; independent of predictions',
        positive_per_label=positive_per_label,negative_per_label=negative_per_label,
        explanation='per-checkpoint FP32 patient-logit LayerCAM; mean of normalized checkpoint maps is a visual summary, not the gradient attribution of ensemble probability',
        source='https://mmcheng.net/layercam/',
        limitations='qualitative sampled analysis; separately normalized eye maps cannot measure relative left/right importance; no validated lesion localization'))
    atomic_json(analysis/'status.json',dict(state='complete',signature=signature,swap_audit_patients_oof=len(oof),
        test_sets={s:int(frame.subset.eq(s).sum()) for s in ('off_site','on_site')},layercam_cases=len(cases),training_modified=False))
    print(f'Post-training audit and LayerCAM complete: {analysis}',flush=True)
