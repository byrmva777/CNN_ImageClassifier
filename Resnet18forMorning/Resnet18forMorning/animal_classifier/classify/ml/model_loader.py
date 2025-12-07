
import torch
import clip
from PIL import Image

class CLIPClassifier:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)

        self.labels = [
            "cat",
            "dog",
            "lion",
            "tiger",
            "horse",
            "bear",
            "elephant",
            "monkey",
            "zebra",
            "cow",
        ]

        self.text_tokens = clip.tokenize(self.labels).to(self.device)

    def predict(self, image_path, topk=5):
        img = Image.open(image_path).convert("RGB")
        image_input = self.preprocess(img).unsqueeze(0).to(self.device)

        with torch.no_grad():

            image_features = self.model.encode_image(image_input)
            text_features = self.model.encode_text(self.text_tokens)


            similarities = (image_features @ text_features.T)[0]
            probs = similarities.softmax(dim=0)

        top_probs, top_idxs = probs.topk(topk)

        results = []
        for p, idx in zip(top_probs, top_idxs):
            label = self.labels[idx]
            results.append((label, float(p.item() * 100)))

        return results
