"""Compare a CNN trained from scratch with pretrained EfficientNet-B0 on CIFAR-10."""

import os
import time
import random
import argparse
import copy
import csv

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models


# ----------------------------- Configuration -----------------------------
SEED = 123
DATA_DIR = "./data"
OUTPUT_DIR = "./results"
BATCH_SIZE = 96
CUSTOM_EPOCHS = 12
EFFICIENTNET_EPOCHS = 3
LEARNING_RATE = 0.0015
IMAGE_SIZE = 128

CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------- Dataset ---------------------------------
def prepare_data(quick=False):
    cifar_mean = (0.4914, 0.4822, 0.4465)
    cifar_std = (0.2470, 0.2435, 0.2616)
    imagenet_mean = (0.485, 0.456, 0.406)
    imagenet_std = (0.229, 0.224, 0.225)

    basic_train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(cifar_mean, cifar_std),
    ])
    basic_eval_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(cifar_mean, cifar_std),
    ])
    large_train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])
    large_eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(imagenet_mean, imagenet_std),
    ])

    raw_train = datasets.CIFAR10(DATA_DIR, train=True, download=True)
    raw_test = datasets.CIFAR10(DATA_DIR, train=False, download=True)

    # Use identical train/validation/test indices for both models.
    generator = torch.Generator().manual_seed(SEED)
    indices = torch.randperm(len(raw_train), generator=generator).tolist()
    if quick:
        train_ids = indices[:1000]
        val_ids = indices[1000:1200]
        test_ids = list(range(500))
    else:
        train_ids = indices[:42000]
        val_ids = indices[42000:]
        test_ids = list(range(len(raw_test)))

    def make_loaders(train_transform, eval_transform):
        train_data = copy.copy(raw_train)
        val_data = copy.copy(raw_train)
        test_data = copy.copy(raw_test)
        train_data.transform = train_transform
        val_data.transform = eval_transform
        test_data.transform = eval_transform

        train_loader = DataLoader(
            Subset(train_data, train_ids), batch_size=BATCH_SIZE,
            shuffle=True, num_workers=2, pin_memory=torch.cuda.is_available()
        )
        val_loader = DataLoader(
            Subset(val_data, val_ids), batch_size=BATCH_SIZE,
            shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available()
        )
        test_loader = DataLoader(
            Subset(test_data, test_ids), batch_size=BATCH_SIZE,
            shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available()
        )
        return train_loader, val_loader, test_loader

    return (
        make_loaders(basic_train_transform, basic_eval_transform),
        make_loaders(large_train_transform, large_eval_transform),
    )


# ------------------------------- Models ----------------------------------
class SmallImageCNN(nn.Module):
    def __init__(self, number_of_classes=10):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(256, number_of_classes),
        )

    def forward(self, images):
        return self.layers(images)


def build_efficientnet(number_of_classes=10):
    weights = models.EfficientNet_B0_Weights.DEFAULT
    network = models.efficientnet_b0(weights=weights)
    input_features = network.classifier[1].in_features
    network.classifier[1] = nn.Linear(input_features, number_of_classes)
    return network


# ------------------------------- Training --------------------------------
def run_training(model, train_loader, validation_loader, epochs, learning_rate, name, device):
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    best_accuracy = 0.0
    best_weights = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    start = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = total_loss / total
        train_accuracy = correct / total
        val_loss, val_accuracy = evaluate_loss_accuracy(model, validation_loader, loss_function, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_accuracy)

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_weights = copy.deepcopy(model.state_dict())

        print(
            f"{name} | Epoch {epoch + 1}/{epochs} | "
            f"train acc: {train_accuracy:.4f} | val acc: {val_accuracy:.4f}"
        )

    elapsed = time.time() - start
    model.load_state_dict(best_weights)
    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, f"{name}_best.pth"))
    return history, elapsed


@torch.no_grad()
def evaluate_loss_accuracy(model, loader, loss_function, device):
    model.eval()
    loss_sum, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss_sum += loss_function(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return loss_sum / total, correct / total


@torch.no_grad()
def get_predictions(model, loader, device):
    model.eval()
    all_predictions, all_labels = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        all_predictions.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_predictions)


def calculate_scores(true_labels, predictions, class_count=10):
    matrix = np.zeros((class_count, class_count), dtype=int)
    for actual, predicted in zip(true_labels, predictions):
        matrix[actual, predicted] += 1

    accuracy = np.trace(matrix) / max(matrix.sum(), 1)
    class_f1 = []
    for class_id in range(class_count):
        tp = matrix[class_id, class_id]
        fp = matrix[:, class_id].sum() - tp
        fn = matrix[class_id, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        class_f1.append(2 * precision * recall / (precision + recall)
                        if precision + recall else 0)
    return accuracy, float(np.mean(class_f1)), matrix


# ------------------------------ Reporting --------------------------------
def save_training_plot(histories):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for name, history in histories.items():
        axes[0].plot(history["train_loss"], label=f"{name} train")
        axes[0].plot(history["val_loss"], linestyle="--", label=f"{name} validation")
        axes[1].plot(history["train_acc"], label=f"{name} train")
        axes[1].plot(history["val_acc"], linestyle="--", label=f"{name} validation")
    axes[0].set_title("Loss during training")
    axes[1].set_title("Accuracy during training")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend(fontsize=8)
        axis.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "training_curves.png"), dpi=150)
    plt.close()


def save_confusion_matrices(results):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, (name, (_, _, matrix)) in zip(axes, results.items()):
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(name)
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("True label")
        axis.set_xticks(range(10))
        axis.set_yticks(range(10))
        axis.set_xticklabels(CLASS_NAMES, rotation=90, fontsize=8)
        axis.set_yticklabels(CLASS_NAMES, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Compare a custom CNN with pretrained EfficientNet-B0.")
    parser.add_argument("--quick", action="store_true", help="Run a small test to check the code.")
    parser.add_argument("--custom-epochs", type=int, default=CUSTOM_EPOCHS)
    parser.add_argument("--efficientnet-epochs", type=int, default=EFFICIENTNET_EPOCHS)
    args = parser.parse_args()

    set_seed()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running on:", device)

    (custom_data, efficient_data) = prepare_data(quick=args.quick)
    custom_train, custom_val, custom_test = custom_data
    efficient_train, efficient_val, efficient_test = efficient_data

    custom_model = SmallImageCNN().to(device)
    efficient_model = build_efficientnet().to(device)

    print("\nTraining the CNN built from scratch...")
    custom_history, custom_time = run_training(
        custom_model, custom_train, custom_val,
        1 if args.quick else args.custom_epochs, LEARNING_RATE,
        "custom_cnn", device
    )

    print("\nFine-tuning pretrained EfficientNet-B0...")
    efficient_history, efficient_time = run_training(
        efficient_model, efficient_train, efficient_val,
        1 if args.quick else args.efficientnet_epochs, 0.0002,
        "efficientnet_b0", device
    )

    custom_true, custom_pred = get_predictions(custom_model, custom_test, device)
    efficient_true, efficient_pred = get_predictions(efficient_model, efficient_test, device)
    assert np.array_equal(custom_true, efficient_true)

    custom_scores = calculate_scores(custom_true, custom_pred)
    efficient_scores = calculate_scores(efficient_true, efficient_pred)
    results = {
        "Custom CNN": custom_scores,
        "EfficientNet-B0": efficient_scores,
    }

    print("\nTest-set comparison")
    print("-" * 55)
    for name, (accuracy, macro_f1, _) in results.items():
        print(f"{name:18s} Accuracy: {accuracy * 100:.2f}% | Macro F1: {macro_f1 * 100:.2f}%")

    with open(os.path.join(OUTPUT_DIR, "model_comparison.csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["Model", "Epochs", "Training time (seconds)", "Test accuracy", "Macro F1"])
        writer.writerow(["Custom CNN", 1 if args.quick else args.custom_epochs,
                         round(custom_time, 2), round(custom_scores[0], 4), round(custom_scores[1], 4)])
        writer.writerow(["Pretrained EfficientNet-B0", 1 if args.quick else args.efficientnet_epochs,
                         round(efficient_time, 2), round(efficient_scores[0], 4), round(efficient_scores[1], 4)])

    save_training_plot({"Custom CNN": custom_history, "EfficientNet-B0": efficient_history})
    save_confusion_matrices(results)
    print("\nSaved models, plots and comparison table in:", OUTPUT_DIR)
    print("Note: use the full run (without --quick) for the final reported results.")


if __name__ == "__main__":
    main()
