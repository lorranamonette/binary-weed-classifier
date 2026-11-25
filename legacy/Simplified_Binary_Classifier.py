#!/usr/bin/env python3

#Final Project - Binary Weed Classifier
#Train a model to identify ONE specific weed species (target) vs. everything else (non-target)

"""
Pipeline:
1) Load balanced dataset (target weed vs all others)
2) Fine-tune pre-trained Vision Transformer
3) Evaluate on test set
4) Predict unknown images
5) Generate pixel-level detection visualizations
"""


import os
import torch # Deep learning framework
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image # Image loading
from pathlib import Path

# Machine learning utilities
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# PyTorch data handling
from torch.utils.data import Dataset

# Image preprocessing and augmentation
from torchvision.transforms import Compose, Normalize, RandomHorizontalFlip, RandomResizedCrop, ToTensor, Resize, CenterCrop

# Pre-trained Vision Transformer
from transformers import ViTImageProcessor, ViTForImageClassification, TrainingArguments, Trainer

# For resizing attention maps
from scipy.ndimage import zoom

# ==================== CONFIGURATION ====================
CONFIG = {
    # Data paths
    'train_data_path': "/home/alorran/MH_Computer_vision/MH-Weed16/Individual Weed Species/16 Classes of Weed_Species/Individual Weed_Species",
    'unknown_data_path': "/home/alorran/MH_Computer_vision/MH-Weed16/Crop with Weeds/Canon Camera_Clicks/Canon Camera_Clicks",
    
    # Output settings
    'output_dir': "simplified-binary-weed-classifier-2",
    
    # Model settings
    'model_name': "google/vit-base-patch16-224",
    'target_species': "13.Harali_(Cynodon_dactylon)",
    
    # Training parameters
    'batch_size': 16, # Images per bath
    'epochs': 10, # Number of training passes through data
    'learning_rate': 2e-4, # How fast the model learns
    'balance_classes': True # Same number of positive/negative examples
}

# ==================== DATASET ====================
class WeedDataset(Dataset):
    """
    PyTorch Dataset for weed images - loads images from disk and applies transformations
    """
    def __init__(self, paths, labels, transform):
        self.paths = paths # list of image file paths
        self.labels = labels # list of labels (0 = non-target, 1 = target)
        self.transform = transform # image transformations to apply
    
    def __len__(self):
        return len(self.paths) # return number of images
    
    def __getitem__(self, idx): #Load and return one image with its label
        image = Image.open(self.paths[idx]).convert("RGB")
        return {"pixel_values": self.transform(image), "label": self.labels[idx]}

# ==================== DATA LOADING ====================
def load_data(base_path, target_species, balance=True):
    """
    Load and balance training data
    base_path = root folder with species subfolders
    target_species = name of target weed folder
    balance = whether to balance class sizes

    Returns:
        paths: list of image paths
        labels: list of binary labels (0 = non-target, 1 = target)
    """
    base_path = Path(base_path)
    
    # Load target species (positive class = 1)
    target_dir = base_path / target_species
    positive = [str(f) for f in target_dir.glob('*.png')] + [str(f) for f in target_dir.glob('*.jpg')]
    
    # Load all other species (negative class = 0)
    negative = []
    for species_dir in base_path.iterdir():
        if species_dir.is_dir() and species_dir.name != target_species:
            negative.extend([str(f) for f in species_dir.glob('*.png')])
            negative.extend([str(f) for f in species_dir.glob('*.jpg')])
    
    # Balance classes (same number of positive and negative)
    if balance:
        min_size = min(len(positive), len(negative))
        positive = np.random.choice(positive, min_size, replace=False).tolist()
        negative = np.random.choice(negative, min_size, replace=False).tolist()
    
    # Combine and shuffle
    paths = positive + negative
    labels = [1] * len(positive) + [0] * len(negative)
    combined = list(zip(paths, labels))
    np.random.shuffle(combined) # shuffle to mix positive and negative
    paths, labels = zip(*combined)
    
    print(f"Loaded: {len(positive)} target, {len(negative)} non-target")
    return list(paths), list(labels)

def load_unknown_images(path):
    """
    Load unknown images (handles flat and nested structures)
        flat = images directly in folder
        nested = images in subfolders
    """
    path = Path(path)
    
    # Try flat structure first
    images = list(path.glob('*.jpg')) + list(path.glob('*.png')) + list(path.glob('*.JPG')) + list(path.glob('*.PNG'))
    
    if images:
        print(f"Found {len(images)} images (flat structure)")
        return [str(img) for img in images]
    
    # Try nested structure
    images = list(path.rglob('*.jpg')) + list(path.rglob('*.png'))
    print(f"Found {len(images)} images (nested structure)")
    return [str(img) for img in images]


# ==================== EVALUATION FIGURES GENERATION ====================
def generate_evaluation_figures(y_true, y_pred, predictions_logits, target_species, output_dir, 
                                train_size, val_size, test_size):
    """
    Generate evaluation figures.
    
    Creates 4 figures:
    1. Performance metrics bar chart (Accuracy, Precision, Recall, F1, Specificity)
    2. Confidence distribution histogram (by prediction and correctness)
    3. Dataset distribution bar chart (train/val/test splits)
    4. Detailed metrics summary (text-based report)
    """
    print("\nGenerating evaluation figures...")
    
    # Calculate confusion matrix values
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Calculate all performance metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # Convert logits to probabilities
    probs = torch.nn.functional.softmax(torch.tensor(predictions_logits), dim=-1).numpy()
    
    # Figure 1: Performance Metrics Bar Chart
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'Specificity']
    values = [accuracy, precision, recall, f1, specificity]
    colors = ['#1a9641', '#d7191c', '#2c7bb6', '#fdae61', '#1a9641']
    
    bars = ax.bar(metrics, values, color=colors, width=0.6)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{value:.4f}',
               ha='center', va='bottom', fontweight='bold', fontsize=12)
    
    # Add 95% threshold line
    ax.axhline(y=0.95, color='gray', linestyle='--', alpha=0.7, linewidth=2)
    ax.text(4.3, 0.96, '95% threshold', fontsize=10, color='gray')
    
    ax.set_ylabel('Score', fontweight='bold', fontsize=14)
    ax.set_xlabel('Metric', fontweight='bold', fontsize=14)
    ax.set_title('Model Performance Metrics', fontweight='bold', fontsize=16, pad=20)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/performance_metrics.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: performance_metrics.png")
    
    # Figure 2: Confidence Distribution
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Left: Distribution by prediction
    for pred, color, label in [(0, '#2c7bb6', 'Non-target'), (1, '#d7191c', target_species)]:
        data = probs[y_pred == pred, 1]  # Probability of positive class
        ax1.hist(data, bins=30, alpha=0.7, color=color, label=label, edgecolor='black')
    
    ax1.axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
    ax1.set_xlabel('Probability of Target Weed', fontweight='bold', fontsize=12)
    ax1.set_ylabel('Count', fontweight='bold', fontsize=12)
    ax1.set_title('Confidence Distribution by Prediction', fontweight='bold', fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3)
    
    # Right: Correct vs Incorrect
    correct = (y_true == y_pred)
    confidence = np.max(probs, axis=1)  # Confidence in prediction
    
    ax2.hist(confidence[correct], bins=30, alpha=0.7, color='#1a9641', 
            label='Correct', edgecolor='black')
    ax2.hist(confidence[~correct], bins=30, alpha=0.7, color='#d7191c',
            label='Incorrect', edgecolor='black')
    
    ax2.set_xlabel('Prediction Confidence', fontweight='bold', fontsize=12)
    ax2.set_ylabel('Count', fontweight='bold', fontsize=12)
    ax2.set_title('Confidence: Correct vs Incorrect', fontweight='bold', fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/confidence_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: confidence_distribution.png")
    
    # Figure 3: Dataset Distribution
    
    fig, ax = plt.subplots(figsize=(10, 7))
    
    splits = ['Training', 'Validation', 'Test']
    # Assuming balanced classes
    neg_counts = [train_size//2, val_size//2, test_size//2]
    pos_counts = [train_size//2, val_size//2, test_size//2]
    
    x = np.arange(len(splits))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, neg_counts, width, label='Non-target', color='#2c7bb6')
    bars2 = ax.bar(x + width/2, pos_counts, width, label=target_species, color='#d7191c')
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    ax.set_ylabel('Number of Images', fontweight='bold', fontsize=14)
    ax.set_xlabel('Dataset Split', fontweight='bold', fontsize=14)
    ax.set_title('Dataset Distribution Across Splits', fontweight='bold', fontsize=16, pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.legend(fontsize=12)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/dataset_distribution.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: dataset_distribution.png")
    
    # Figure 4: Detailed Metrics Summary
    
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('off')
    
    # Create summary text
    summary_text = f"""
    MODEL PERFORMANCE SUMMARY
    {'='*50}
    
    Target Species: {target_species}
    
    CONFUSION MATRIX
    ────────────────────────────────────────
    True Positives (TP):    {tp:>4d}  Correctly identified as target
    True Negatives (TN):    {tn:>4d}  Correctly identified as non-target
    False Positives (FP):   {fp:>4d}  Incorrectly identified as target
    False Negatives (FN):   {fn:>4d}  Missed target weed
    
    PERFORMANCE METRICS
    ────────────────────────────────────────
    Accuracy:               {accuracy:.4f}  ({accuracy*100:.2f}%)
    Precision:              {precision:.4f}  ({precision*100:.2f}%)
    Recall (Sensitivity):   {recall:.4f}  ({recall*100:.2f}%)
    Specificity:            {specificity:.4f}  ({specificity*100:.2f}%)
    F1-Score:               {f1:.4f}  ({f1*100:.2f}%)
    
    False Positive Rate:    {fp/(fp+tn):.4f}  ({fp/(fp+tn)*100:.2f}%)
    False Negative Rate:    {fn/(fn+tp):.4f}  ({fn/(fn+tp)*100:.2f}%)
    
    DATASET INFORMATION
    ────────────────────────────────────────
    Training samples:       {train_size:>4d}
    Validation samples:     {val_size:>4d}
    Test samples:           {test_size:>4d}
    Total:                  {train_size + val_size + test_size:>4d}
    """
    
    ax.text(0.5, 0.5, summary_text, 
           transform=ax.transAxes,
           fontsize=11,
           verticalalignment='center',
           horizontalalignment='center',
           fontfamily='monospace',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/metrics_summary.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("  ✓ Saved: metrics_summary.png")
    
    print(f"\n✓ All evaluation figures saved to: {output_dir}/")


# ==================== TRAINING ====================
def train_model(paths, labels, target_species, config):
    """
    Train binary classifier
        1) load pre-trained Vision Transformer
        2) split data (70% train, 15% val, 15% test)
        3) create datasets with augmentation
        4) fine-tune model on weed data
        5) evaluate on test set
    """
    # load image processor (provides normalization values)
    processor = ViTImageProcessor.from_pretrained(config['model_name'])
    
    # Split data - stratify keeps class balance in each split
    train_paths, test_paths, train_labels, test_labels = train_test_split(
        paths, labels, test_size=0.3, random_state=42, stratify=labels
    )
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        test_paths, test_labels, test_size=0.5, random_state=42, stratify=test_labels
    )
    
    # Create transforms (WITH augmentation to prevent overfitting)
    train_transform = Compose([
        RandomResizedCrop(224), # random crop and resize
        RandomHorizontalFlip(), # random flip (50% chance)
        ToTensor(), # convert to tensor
        Normalize(processor.image_mean, processor.image_std)
    ])
    
    # Validation/test transforms (NO augmentation)
    val_transform = Compose([
        Resize(size=(224, 224)),
        ToTensor(),
        Normalize(processor.image_mean, processor.image_std)
    ])
    
    # Create datasets
    train_ds = WeedDataset(train_paths, train_labels, train_transform)
    val_ds = WeedDataset(val_paths, val_labels, val_transform)
    test_ds = WeedDataset(test_paths, test_labels, val_transform)
    
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    
    # Initialize model - load pre-trained model and adpat for binary classification
    model = ViTForImageClassification.from_pretrained(
        config['model_name'],
        num_labels=2, # change to binary classification
        ignore_mismatched_sizes=True,
        attn_implementation="eager" # required for attention extraction
    )
    
    # Training arguments
    args = TrainingArguments(
        output_dir=config['output_dir'],
        num_train_epochs=config['epochs'],
        per_device_train_batch_size=config['batch_size'],
        per_device_eval_batch_size=config['batch_size'],
        learning_rate=config['learning_rate'],
        eval_strategy="steps", # evaluate every N steps
        eval_steps=100,
        save_steps=100,
        logging_steps=50,
        load_best_model_at_end=True, # keep best model based on val loss
        fp16=torch.cuda.is_available(),
        report_to='none'
    )
    
    # Train
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=processor
    )
    
    print("\nTraining...")
    trainer.train()
    
    # Evaluate on test set
    print("\nEvaluating...")
    predictions = trainer.predict(test_ds)
    y_true = predictions.label_ids
    y_pred = predictions.predictions.argmax(1)
    
    # Print classification report
    print("\n" + "="*60)
    class_names = ["Non-target", target_species]
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"\nTP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}")
    print(f"Accuracy: {(tp+tn)/(tp+tn+fp+fn):.4f}")
    
    # Save confusion matrix
    plt.figure(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap='Blues')
    plt.savefig(f"{config['output_dir']}/confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()

    # Generate additional evaluation figures
    generate_evaluation_figures(y_true, y_pred, predictions.predictions, 
                               target_species, config['output_dir'],
                               len(train_ds), len(val_ds), len(test_ds))
    
    
    return model, processor

# ==================== PREDICTION ====================
def predict_images(model, processor, image_paths, target_species, threshold=0.5):
    """
    Predict on unknown images
    
    For each image:
        1) preprocess (resize, normalize)
        2) run through model
        3) get probability of target weed
        4) classify based on threshold

    returns:
        predictions - binary predictions (0 or 1)
        confidence - confidence scores (0-1)
    """
    model.eval() # set to evaluation mode
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    # preprocessing (no augmentation) - use whole image
    transform = Compose([
        Resize(size=(224, 224)),
        ToTensor(),
        Normalize(processor.image_mean, processor.image_std)
    ])
    
    predictions = []
    confidences = []
    
    print(f"Predicting {len(image_paths)} images...")
    
    # loop through each image
    for i, img_path in enumerate(image_paths):
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(image_paths)}")
        
        try:
            # load and preprocess
            image = Image.open(img_path).convert("RGB")
            pixel_values = transform(image).unsqueeze(0).to(device)
            
            # run inference
            with torch.no_grad():
                outputs = model(pixel_values)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                pos_prob = probs[0, 1].item()
                pred = 1 if pos_prob >= threshold else 0
                
                predictions.append(pred)
                confidences.append(pos_prob)
        except Exception as e:
            print(f"Error on {img_path}: {e}")
            predictions.append(0)
            confidences.append(0)
    
    # Summary
    num_positive = sum(predictions)
    print(f"\nResults:")
    print(f"  {target_species}: {num_positive}/{len(predictions)} ({100*num_positive/len(predictions):.1f}%)")
    print(f"  Avg confidence: {np.mean(confidences):.2%}")
    
    return predictions, confidences

# ==================== VISUALIZATION ====================
def visualize_detections(model, processor, image_paths, target_species, max_images=30):
    """
    Create detection visualizations
        creates 4-panel detection visualization showing where model looks
    """
    output_dir = f"{CONFIG['output_dir']}/detections"
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    transform = Compose([
        Resize(size=(224, 224)),
        ToTensor(),
        Normalize(processor.image_mean, processor.image_std)
    ])
    
    print(f"Creating {min(max_images, len(image_paths))} visualizations...")
    
    for i, img_path in enumerate(image_paths[:max_images]):
        try:
            # load image
            image = Image.open(img_path).convert("RGB")
            pixel_values = transform(image).unsqueeze(0).to(device)
            
            # Get prediction and attention
            with torch.no_grad():
                outputs = model(pixel_values, output_attentions=True)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
                pos_prob = probs[0, 1].item()
                pred = outputs.logits.argmax(-1).item()
                
                # Get attention map
                attentions = outputs.attentions
                attention_map = torch.eye(attentions[0].shape[-1]).to(device)
                
                for attention in attentions:
                    attention_heads = attention.mean(dim=1)
                    attention_heads = attention_heads + torch.eye(attention_heads.shape[-1]).to(device)
                    attention_heads = attention_heads / attention_heads.sum(dim=-1, keepdim=True)
                    attention_map = torch.matmul(attention_heads, attention_map)
                
                attention_map = attention_map[0, 0, 1:].reshape(14, 14).cpu().numpy()
                
                # Resize attention to image size
                zoom_factors = (image.size[1] / 14, image.size[0] / 14)
                attention_resized = zoom(attention_map, zoom_factors, order=1)
                
                # Normalize and threshold
                attention_norm = (attention_resized - attention_resized.min()) / (attention_resized.max() - attention_resized.min())
                mask = (attention_norm > 0.5).astype(np.uint8)
            
            # Create 4-panel visualization
            fig, axes = plt.subplots(1, 4, figsize=(20, 5))
            
            # panel 1: original image
            axes[0].imshow(image)
            axes[0].set_title("Original")
            axes[0].axis('off')
            
            # panel 2: attention heat map
            axes[1].imshow(image)
            axes[1].imshow(attention_resized, cmap='jet', alpha=0.5)
            axes[1].set_title("Attention Heatmap")
            axes[1].axis('off')
            
            #panel 3: binary mask
            axes[2].imshow(mask, cmap='gray')
            axes[2].set_title("Binary Mask")
            axes[2].axis('off')
            
            # panel 4: overlay with prediction
            axes[3].imshow(image)
            overlay = np.zeros((*mask.shape, 4))
            overlay[mask == 1] = [1, 0, 0, 0.5] if pred == 1 else [0, 0, 1, 0.3]
            axes[3].imshow(overlay)
            axes[3].set_title(f"{'Target' if pred == 1 else 'Non-target'}\n{pos_prob:.2%}")
            axes[3].axis('off')
            
            plt.tight_layout()
            plt.savefig(f"{output_dir}/detection_{i+1:03d}.png", dpi=150, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            print(f"Error visualizing {img_path}: {e}")
    
    print(f"Visualizations saved to {output_dir}/")

# ==================== MAIN ====================
def main():
    
    """
    Main pipeline:
    1) Load balanced training data
    2) Train binary classifier
    3) Generate evaluation figures
    4) Predict on unknown images
    5) Generate visualizations
    """
    
    print("BINARY WEED CLASSIFIER (SIMPLIFIED)")
    print(f"Target: {CONFIG['target_species']}")
    
    # Step 1: Load data
    paths, labels = load_data(
        CONFIG['train_data_path'],
        CONFIG['target_species'],
        CONFIG['balance_classes']
    )
    
    # Step 2: Train
    model, processor = train_model(paths, labels, CONFIG['target_species'], CONFIG)
    
    # Step 3: Predict on unknown images
    if CONFIG['unknown_data_path'] and os.path.exists(CONFIG['unknown_data_path']):
        unknown_paths = load_unknown_images(CONFIG['unknown_data_path'])
        
        if unknown_paths:
            predictions, confidences = predict_images(
                model, processor, unknown_paths, CONFIG['target_species']
            )
            
            # Step 4: Create visualizations
            visualize_detections(
                model, processor, unknown_paths, CONFIG['target_species'], max_images=30
            )
    
    print("COMPLETE!")
    print(f"Results saved to: {CONFIG['output_dir']}/")
    print("\nGenerated files:")
    print("confusion_matrix.png")
    print("performance_metrics.png")
    print("confidence_distribution.png")
    print("dataset_distribution.png")
    print("metrics_summary.png")
    print("detections/ (folder with visualizations)")

if __name__ == "__main__":
    main()