# Error : lpip Formula
# Setting OPtimizer for wrong lpip values

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.utils import save_image
from PIL import Image
import warnings
import torch.nn.functional as F

# --- METRICS & UTILS ---
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure, LearnedPerceptualImagePatchSimilarity
from torch.nn.utils import spectral_norm 

# Stop warnings
warnings.filterwarnings("ignore")

LOG_FILE = "training_log.txt"
if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w") as f:
        f.write("Epoch, G_loss, D_loss, PSNR, SSIM, LPIPS\n")

# --- CONFIGURATION ---
TRAIN_PATH = r"C:\Users\Asus\Desktop\WorkSpace\Research_Work\RRHID GAN + Transformer\RRSHID\moderate_fog\train"
VAL_PATH = r"C:\Users\Asus\Desktop\WorkSpace\Research_Work\RRHID GAN + Transformer\RRSHID\moderate_fog\test"

BATCH_SIZE = 1          
ACCUMULATION_STEPS = 4  
LR = 0.0002
EPOCHS = 400           
LAMBDA_L1 = 50          
LAMBDA_VGG = 15         
EDGE_WEIGHT = 10       
FFT_WEIGHT = 0.05       
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f" Launching Training on: {DEVICE}")

os.makedirs("output_images_final", exist_ok=True)
os.makedirs("saved_models", exist_ok=True)

# --- 1. DATASET (FIXED SEED LOGIC) ---
class RRSHIDDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.hazy_path = os.path.join(root_dir, 'hazy')
        self.clear_path = os.path.join(root_dir, 'clear')
        self.images = sorted(os.listdir(self.hazy_path))
        self.transform = transform

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        hazy_img = Image.open(os.path.join(self.hazy_path, img_name)).convert("RGB")
        clear_img = Image.open(os.path.join(self.clear_path, img_name)).convert("RGB")
        
        if self.transform:
            # ✅ BUG FIX: Explicitly sample an integer seed first
            seed = torch.randint(0, 2**32, (1,)).item()
            
            # Apply to hazy
            torch.manual_seed(seed)
            hazy_img = self.transform(hazy_img)
            
            # Apply SAME seed to clear
            torch.manual_seed(seed)
            clear_img = self.transform(clear_img)
            
        return hazy_img, clear_img

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

# --- 2. LOSSES ---

psnr_calc = PeakSignalNoiseRatio(data_range=1.0).to(DEVICE)
ssim_calc = StructuralSimilarityIndexMeasure(data_range=1.0).to(DEVICE)
lpips_calc = LearnedPerceptualImagePatchSimilarity(net_type='vgg').to(DEVICE)

class VGGLoss(nn.Module):
    def __init__(self):
        super(VGGLoss, self).__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[:35]
        self.vgg = vgg.eval()
        for param in self.vgg.parameters():
            param.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
            
    def forward(self, x, y):
        x = (x - self.mean) / self.std
        y = (y - self.mean) / self.std
        return nn.functional.l1_loss(self.vgg(x), self.vgg(y))

class EdgeLoss(nn.Module):
    def __init__(self):
        super(EdgeLoss, self).__init__()
        k = torch.Tensor([[.05, .25, .4, .25, .05]])
        self.kernel = torch.matmul(k.t(),k).unsqueeze(0).repeat(3,1,1,1)
        if torch.cuda.is_available(): self.kernel = self.kernel.cuda()
        self.loss = nn.L1Loss()

    def conv_gauss(self, img):
        n_channels, _, kw, kh = self.kernel.shape
        img = nn.functional.pad(img, (kw//2, kw//2, kh//2, kh//2), mode='replicate')
        return nn.functional.conv2d(img, self.kernel, groups=n_channels)

    def laplacian_kernel(self, current):
        filtered = self.conv_gauss(current)
        down = filtered[:,:,::2,::2]
        new_filter = torch.zeros_like(filtered)
        new_filter[:,:,::2,::2] = down*4
        filtered = self.conv_gauss(new_filter)
        diff = current - filtered
        return diff

    def forward(self, x, y):
        return self.loss(self.laplacian_kernel(x), self.laplacian_kernel(y))

class FFTLoss(nn.Module):
    def __init__(self):
        super(FFTLoss, self).__init__()
        self.l1 = nn.L1Loss()
    def forward(self, fake, real):
        fake_fft = torch.fft.rfft2(fake, norm='backward')
        real_fft = torch.fft.rfft2(real, norm='backward')
        loss_amp = self.l1(torch.abs(fake_fft), torch.abs(real_fft))
        loss_phase = self.l1(torch.angle(fake_fft), torch.angle(real_fft))
        return loss_amp + 0.5 * loss_phase

class EMA:
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.register()
    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}
    def state_dict(self): return self.shadow
    def load_state_dict(self, state_dict): self.shadow = state_dict

# --- 3. MODEL ARCHITECTURE ---

# ✅ FIX: Removed unused 'size' argument
class TransformerBlock(nn.Module):
    def __init__(self, channels):
        super(TransformerBlock, self).__init__()
        self.flatten = nn.Flatten(2) 
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=4, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(channels, channels*2), nn.ReLU(), nn.Linear(channels*2, channels))
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

    def forward(self, x):
        b, c, h, w = x.shape
        x_flat = x.view(b, c, -1).permute(0, 2, 1) 
        attn_out, _ = self.attn(x_flat, x_flat, x_flat)
        x_flat = self.norm1(x_flat + attn_out)
        out = self.norm2(x_flat + self.ff(x_flat))
        return out.permute(0, 2, 1).view(b, c, h, w)

class GeneratorUNet(nn.Module):
    
    def __init__(self):
        super(GeneratorUNet, self).__init__()
        self.down1 = self.conv_block(3, 64, normalize=False)
        self.down2 = self.conv_block(64, 128)
        self.down3 = self.conv_block(128, 256)
        
        # Fixed: Removed size arg
        self.trans_mid = TransformerBlock(channels=256)
        
        self.down4 = self.conv_block(256, 512)
        # Fixed: Removed size arg
        self.bottleneck = TransformerBlock(channels=512) 
        
        self.up1 = self.up_block(512, 256) 
        self.up2 = self.up_block(512, 128) 
        self.up3 = self.up_block(256, 64) 
        self.up4 = self.up_block(128, 64)   
        self.final = nn.Sequential(nn.Conv2d(64, 3, 3, 1, 1), nn.Tanh())

    def conv_block(self, in_channels, out_channels, normalize=True):
        layers = [nn.Conv2d(in_channels, out_channels, 4, 2, 1, bias=False)]
        if normalize:
            layers.append(nn.InstanceNorm2d(out_channels, affine=True)) 
        layers.append(nn.LeakyReLU(0.2))
        return nn.Sequential(*layers)

    def up_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(out_channels, affine=True), 
            nn.ReLU()
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d3 = self.trans_mid(d3)
        d4 = self.down4(d3)
        b = self.bottleneck(d4)
        u1 = torch.cat((self.up1(b), d3), 1) 
        u2 = torch.cat((self.up2(u1), d2), 1)
        u3 = torch.cat((self.up3(u2), d1), 1)
        return self.final(self.up4(u3))

# ✅ FIX: Removed InstanceNorm for better SpectralNorm Stability
def SN(module):
    return spectral_norm(module)

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            SN(nn.Conv2d(6, 64, 4, 2, 1)),
            nn.LeakyReLU(0.2),

            SN(nn.Conv2d(64, 128, 4, 2, 1)),
            # Removed InstanceNorm here
            nn.LeakyReLU(0.2),

            SN(nn.Conv2d(128, 256, 4, 2, 1)),
            # Removed InstanceNorm here
            nn.LeakyReLU(0.2),

            SN(nn.Conv2d(256, 1, 4, 1, 1))
        )
    def forward(self, img_A, img_B):
        # return self.model(torch.cat((img_A, img_B), 1))
        return torch.clamp(self.model(torch.cat((img_A, img_B), 1)), -10, 10)

class ColorCalibration(nn.Module):
    def __init__(self, channels=3):
        super(ColorCalibration, self).__init__()
        self.color_matrix = nn.Parameter(torch.eye(channels)) 
        self.bias = nn.Parameter(torch.zeros(channels))
    def forward(self, x):
        b, c, h, w = x.shape
        x_perm = x.permute(0, 2, 3, 1)
        out = torch.matmul(x_perm, self.color_matrix) + self.bias
        return out.permute(0, 3, 1, 2)

# --- 4. VALIDATION FUNCTION ---
def validate(generator, color_module, val_loader):
    generator.eval()
    color_module.eval()
    psnr_calc.reset(); ssim_calc.reset(); lpips_calc.reset()
    
    with torch.no_grad():
        for i, (hazy, clear) in enumerate(val_loader):
            hazy, clear = hazy.to(DEVICE), clear.to(DEVICE)
            hazy_corrected = color_module(hazy)
            
            # TTA
            fake1 = generator(hazy_corrected)
            fake2 = torch.flip(generator(torch.flip(hazy_corrected, [3])), [3])
            fake = (fake1 + fake2) / 2
            
            fake_norm = (fake * 0.5 + 0.5).clamp(0, 1)
            clear_norm = (clear * 0.5 + 0.5).clamp(0, 1)
            
            psnr_calc.update(fake_norm, clear_norm)
            ssim_calc.update(fake_norm, clear_norm)
            # lpips_calc.update(fake_norm, clear_norm)
            lpips_calc.update(fake, clear)

    final_psnr = psnr_calc.compute().item()
    final_ssim = ssim_calc.compute().item()
    final_lpips = lpips_calc.compute().item()
    
    print(f"   >>> VAL: PSNR: {final_psnr:.2f} | SSIM: {final_ssim:.4f} | LPIPS: {final_lpips:.4f}")
    generator.train()
    color_module.train()
    return final_psnr, final_ssim, final_lpips

# --- SETUP ---
train_loader = DataLoader(RRSHIDDataset(TRAIN_PATH, transform=transform), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(RRSHIDDataset(VAL_PATH, transform=transform), batch_size=1, shuffle=False)

gen = GeneratorUNet().to(DEVICE)
disc = Discriminator().to(DEVICE)
color_calib = ColorCalibration().to(DEVICE)

vgg_loss = VGGLoss().to(DEVICE) 
fft_loss = FFTLoss().to(DEVICE)
edge_criterion = EdgeLoss().to(DEVICE)
l1_loss = nn.L1Loss()

opt_gen = optim.Adam(list(gen.parameters()) + list(color_calib.parameters()), lr=LR, betas=(0.5, 0.999))
opt_disc = optim.Adam(disc.parameters(), lr=LR, betas=(0.5, 0.999))
ema = EMA(gen, decay=0.999)

def lambda_rule(epoch):
    return 1.0 - max(0, epoch + 1 - 200) / float(200 + 1)

# scheduler_gen = optim.lr_scheduler.LambdaLR(opt_gen, lr_lambda=lambda_rule)
# scheduler_disc = optim.lr_scheduler.LambdaLR(opt_disc, lr_lambda=lambda_rule)

start_epoch = 0
best_psnr = 0

if os.path.exists("saved_models/latest_checkpoint.pth"):
    checkpoint = torch.load("saved_models/latest_checkpoint.pth")
    gen.load_state_dict(checkpoint['gen_state_dict'])
    disc.load_state_dict(checkpoint['disc_state_dict'])
    color_calib.load_state_dict(checkpoint['color_state_dict'])

    if 'ema_state' in checkpoint: ema.load_state_dict(checkpoint['ema_state'])
    start_epoch = checkpoint['epoch'] + 1
    best_psnr = checkpoint.get('best_psnr', 0)
    print(f"-- Resumed from Epoch {start_epoch} | Best PSNR so far: {best_psnr:.2f}")

# --- INSERT THIS BLOCK BEFORE DEFINING SCHEDULERS ---
# Fix for "initial_lr" KeyError crash
for param_group in opt_gen.param_groups:
    if "initial_lr" not in param_group:
        param_group["initial_lr"] = LR

for param_group in opt_disc.param_groups:
    if "initial_lr" not in param_group:
        param_group["initial_lr"] = LR
# ----------------------------------------------------

# Now define the schedulers as you did:
scheduler_gen = optim.lr_scheduler.LambdaLR(opt_gen, lr_lambda=lambda_rule, last_epoch=start_epoch - 1)
scheduler_disc = optim.lr_scheduler.LambdaLR(opt_disc, lr_lambda=lambda_rule, last_epoch=start_epoch - 1)

# # Tell the scheduler we are NOT starting at 0, but at start_epoch - 1
# scheduler_gen = optim.lr_scheduler.LambdaLR(opt_gen, lr_lambda=lambda_rule, last_epoch=start_epoch - 1)
# scheduler_disc = optim.lr_scheduler.LambdaLR(opt_disc, lr_lambda=lambda_rule, last_epoch=start_epoch - 1)

# --- TRAINING LOOP ---
for epoch in range(start_epoch, EPOCHS):
    epoch_g_loss = 0.0
    epoch_d_loss = 0.0
    
    # Freeze Generator for calibration (First 30 epochs)
    if epoch < 30:
        for p in gen.parameters(): p.requires_grad = False
        # if idx == 0: print("   [Info] Generator Frozen (Calibrating Color)")
        print("   [Info] Generator Frozen (Calibrating Color)")
    else:
        for p in gen.parameters(): p.requires_grad = True

    for idx, (hazy, clear) in enumerate(train_loader):
        hazy, clear = hazy.to(DEVICE), clear.to(DEVICE)

        # ---------------------
        #  TRAIN DISCRIMINATOR
        # ---------------------
        if epoch >= 30:
            with torch.no_grad():
                hazy_corrected = color_calib(hazy)
                fake_clear = gen(hazy_corrected)

            # ✅ FIX: D sees calibrated hazy (detached to stop gradients to color_calib)
            # This ensures D compares Apples to Apples
            hazy_input_d = hazy_corrected.detach()
            
            d_real = disc(hazy_input_d, clear)
            d_fake = disc(hazy_input_d, fake_clear)
            
            loss_real = torch.mean(nn.ReLU()(1.0 - d_real))
            loss_fake = torch.mean(nn.ReLU()(1.0 + d_fake))
            loss_d = (loss_real + loss_fake) / 2
            
            (loss_d / ACCUMULATION_STEPS).backward()
            epoch_d_loss += loss_d.item()

            if (idx + 1) % ACCUMULATION_STEPS == 0:
                opt_disc.step(); opt_disc.zero_grad()
        
        # -----------------
        #  TRAIN GENERATOR
        # -----------------
        hazy_corrected = color_calib(hazy)
        fake_clear = gen(hazy_corrected)
        
        # Stability Check
        if torch.isnan(fake_clear).any():
            print("❌ NaN detected in Generator output!"); break
        
        
            
        loss_total_g = 0
        loss_pixel = l1_loss(fake_clear, clear) * LAMBDA_L1

        if epoch >= 30:
            loss_frequency = fft_loss(fake_clear, clear) * FFT_WEIGHT
            loss_edge = edge_criterion(fake_clear, clear) * EDGE_WEIGHT
        else:
            loss_frequency = 0
            loss_edge = 0

        # loss_frequency = fft_loss(fake_clear, clear) * FFT_WEIGHT
        # loss_edge = edge_criterion(fake_clear, clear) * EDGE_WEIGHT
        loss_total_g += loss_pixel + loss_frequency + loss_edge
        
        if epoch >= 30:
            # ✅ FIX: Generator D loss (using same input logic)
            d_fake = disc(hazy_corrected, fake_clear)
            loss_gan = -torch.mean(d_fake)
            
            fake_norm = (fake_clear + 1) / 2
            clear_norm = (clear + 1) / 2
            loss_perceptual = vgg_loss(fake_norm, clear_norm) * LAMBDA_VGG
            
            # loss_total_g += loss_gan + loss_perceptual
            loss_total_g += 0.5 * loss_gan + loss_perceptual
            
        (loss_total_g / ACCUMULATION_STEPS).backward()
        epoch_g_loss += loss_total_g.item() 

        if (idx + 1) % ACCUMULATION_STEPS == 0:
            opt_gen.step()
            opt_gen.zero_grad()
            if epoch >= 30: ema.update()

        if idx % 200 == 0:
            print(f"Epoch {epoch} | Gan_Loss: {loss_total_g.item():.4f}")
    
    scheduler_gen.step()
    scheduler_disc.step()

    # --- VALIDATION ---
    # if epoch >= 30: ema.apply_shadow()
    if epoch >= 60: ema.apply_shadow()
    current_psnr, current_ssim, current_lpips = validate(gen, color_calib, val_loader)
    # if epoch >= 30: ema.restore()
    if epoch >= 60: ema.restore()

    if current_psnr > best_psnr:
        best_psnr = current_psnr
        # if epoch >= 30: ema.apply_shadow()
        if epoch >= 60: ema.apply_shadow()
        torch.save(gen.state_dict(), "saved_models/best_model.pth")
        if epoch >= 60: ema.restore()
        print(f"-> Saved Best (PSNR: {best_psnr:.2f})")

    avg_g = epoch_g_loss / len(train_loader)
    avg_d = epoch_d_loss / len(train_loader)
    with open(LOG_FILE, "a") as f:
        f.write(f"{epoch}, {avg_g:.4f}, {avg_d:.4f}, {current_psnr:.4f}, {current_ssim:.4f}, {current_lpips:.4f}\n")

    torch.save({
        'epoch': epoch, 
        'gen_state_dict': gen.state_dict(),
        'disc_state_dict': disc.state_dict(), 
        'color_state_dict': color_calib.state_dict(),
        'ema_state': ema.state_dict(),
        'best_psnr': best_psnr
    }, "saved_models/latest_checkpoint.pth")
    
    # if epoch % 5 == 0:
    #     save_image(torch.cat((hazy, fake_clear, clear), dim=3), 
    #          f"output_images_final/epoch_{epoch}.png", normalize=True, value_range=(-1, 1))

    if epoch % 5 == 0:
        torch.save(gen.state_dict(), f"saved_models/epoch_{epoch}.pth")
        
    save_image(torch.cat((hazy, fake_clear, clear), dim=3), 
            f"output_images_final/epoch_{epoch}.png", normalize=True, value_range=(-1, 1))