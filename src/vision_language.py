"""
CLIP-based vision-language grounding for object localization.
"""

import torch
import clip
import numpy as np
from PIL import Image
import cv2
from typing import Tuple, List
import matplotlib.pyplot as plt

class CLIPObjectLocalizer:
    """Uses CLIP to localize objects based on text descriptions."""
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
        # Load CLIP model
        self.model, self.preprocess = clip.load("ViT-B/32", device=device)
        self.model.eval()
        
        print(f"CLIP model loaded on {device}")
    
    def encode_text(self, text_query: str) -> torch.Tensor:
        """Encode text query into CLIP embedding."""
        text = clip.tokenize([text_query]).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        return text_features
    
    def encode_image_patch(self, image: np.ndarray, 
                           bbox: Tuple[int, int, int, int]) -> torch.Tensor:
        """Encode image patch into CLIP embedding."""
        x1, y1, x2, y2 = bbox
        patch = image[y1:y2, x1:x2]
        
        # Convert to PIL and preprocess
        patch_pil = Image.fromarray(patch.astype(np.uint8))
        patch_tensor = self.preprocess(patch_pil).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            image_features = self.model.encode_image(patch_tensor)
            image_features /= image_features.norm(dim=-1, keepdim=True)
        
        return image_features
    
    def compute_similarity(self, text_features: torch.Tensor,
                          image_features: torch.Tensor) -> float:
        """Compute cosine similarity between text and image embeddings."""
        similarity = (text_features @ image_features.T).item()
        return similarity
    
    def segmentation_based_search(self, image: np.ndarray,
                                  seg_mask: np.ndarray,
                                  text_query: str) -> Tuple[Tuple[int, int, int, int], float, int]:
        """
        Find object location by extracting exact bounding boxes from the PyBullet segmentation mask
        and then scoring them with CLIP.
        """
        # Clean text query: e.g., "pick the master chef can" -> "a photo of a master chef can"
        clean_query = text_query.lower()
        for prefix in ["pick the ", "pick a ", "pick ", "grasp the ", "grasp a ", "grasp "]:
            if clean_query.startswith(prefix):
                clean_query = clean_query[len(prefix):]
                break
        
        prompt = f"a photo of a {clean_query}"
        
        # Encode text query once
        text_features = self.encode_text(prompt)
        
        # In PyBullet, body IDs >= 3 are spawned objects (0=plane, 1=table, 2=robot)
        unique_ids = np.unique(seg_mask)
        object_ids = [uid for uid in unique_ids if (uid & ((1 << 24) - 1)) >= 3]
        
        best_bbox = None
        best_score = -1
        best_obj_id = -1
        
        for obj_id in object_ids:
            # Extract the precise mask for this object
            mask = (seg_mask & ((1 << 24) - 1)) == obj_id
            y, x = np.where(mask)
            if len(x) == 0:
                continue
                
            x1, y1 = np.min(x), np.min(y)
            x2, y2 = np.max(x), np.max(y)
            
            # Add small padding to capture visual context better
            pad = 10
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(image.shape[1], x2 + pad)
            y2 = min(image.shape[0], y2 + pad)
            
            bbox = (x1, y1, x2, y2)
            
            # Encode patch
            image_features = self.encode_image_patch(image, bbox)
            
            # Compute similarity
            score = self.compute_similarity(text_features, image_features)
            
            if score > best_score:
                best_score = score
                best_bbox = bbox
                best_obj_id = obj_id
        
        # Fallback if no objects found in segmentation mask
        if best_bbox is None:
            height, width = image.shape[:2]
            best_bbox = (width//4, height//4, 3*width//4, 3*height//4)
            best_score = 0.0
            best_obj_id = -1
            
        return best_bbox, best_score, best_obj_id
    
    def visualize_detection(self, image: np.ndarray,
                           bbox: Tuple[int, int, int, int],
                           text_query: str,
                           score: float,
                           save_path: str = None):
        """Visualize detection result."""
        viz_image = image.copy()
        x1, y1, x2, y2 = bbox
        
        # Draw bounding box
        cv2.rectangle(viz_image, (x1, y1), (x2, y2), (0, 255, 0), 3)
        
        # Add text
        label = f"{text_query}: {score:.3f}"
        cv2.putText(
            viz_image, label, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )
        
        if save_path:
            cv2.imwrite(save_path, cv2.cvtColor(viz_image, cv2.COLOR_RGB2BGR))
        
        return viz_image
