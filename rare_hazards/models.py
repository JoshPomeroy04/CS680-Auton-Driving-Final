"""Return detections in one shared format: {boxes: xyxy, scores, labels}.

Florence-2 predictions are returned as unscored boxes.
"""
FLORENCE_FT_MODEL = "florence2_base_ft"
FLORENCE_FT_CHECKPOINT = "florence-community/Florence-2-base-ft"
FLORENCE_OPEN_VOCAB_MODEL = "florence2_base_ft_open_vocab"
FLORENCE_OPEN_VOCAB_TASK = "<OPEN_VOCABULARY_DETECTION>"
MODEL_NAMES = ("yolo26n", "grounding_dino_tiny", FLORENCE_FT_MODEL, FLORENCE_OPEN_VOCAB_MODEL)


def _clean(boxes, scores, labels, max_det):
    # Preserve confidence rank when the model provides detection scores.
    ids = list(range(len(boxes)))
    if scores and all(s is not None for s in scores):
        ids.sort(key=lambda k: scores[k], reverse=True)
    ids = ids[:max_det]
    return {"boxes": [[float(v) for v in boxes[k]] for k in ids],
            "scores": [None if scores[k] is None else float(scores[k]) for k in ids],
            "labels": [str(labels[k]) for k in ids]}


class YOLO26:
    def __init__(self, device, max_det=100):
        from ultralytics import YOLO
        self.model = YOLO("yolo26n.pt")
        self.device = device
        self.max_det = max_det

    def predict(self, image):
        result = self.model.predict(source=image, device=self.device, imgsz=640,
                                    conf=0.001, max_det=self.max_det, nms=False, verbose=False)[0]
        boxes = result.boxes.xyxy.detach().cpu().tolist()
        scores = result.boxes.conf.detach().cpu().tolist()
        labels = [result.names[int(i)] for i in result.boxes.cls.detach().cpu().tolist()]
        return _clean(boxes, scores, labels, self.max_det)


class GroundingDINOTiny:
    def __init__(self, device, prompts, max_det=100):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.device, self.prompts, self.max_det = device, prompts, max_det
        self.processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            "IDEA-Research/grounding-dino-tiny").to(device).eval()

    def predict(self, image):
        import torch
        inputs = self.processor(images=image, text=[self.prompts], return_tensors="pt").to(self.device)
        with torch.inference_mode():
            output = self.model(**inputs)
        r = self.processor.post_process_grounded_object_detection(
            output, input_ids=inputs["input_ids"], threshold=0.05,
            text_threshold=0.25, target_sizes=[(image.height, image.width)])[0]
        labels = r["text_labels"] if "text_labels" in r else r.get("labels", [])
        return _clean(r["boxes"].detach().cpu().tolist(),
                      r["scores"].detach().cpu().tolist(), labels, self.max_det)


class Florence2BaseFT:
    def __init__(self, device, max_det=100, *, task="<OD>"):
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        self.device, self.max_det = device, max_det
        self.dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.task = task
        self.processor = AutoProcessor.from_pretrained(FLORENCE_FT_CHECKPOINT)
        self.model = Florence2ForConditionalGeneration.from_pretrained(
            FLORENCE_FT_CHECKPOINT, torch_dtype=self.dtype).to(device).eval()

    def predict(self, image):
        return self._predict_prompt(image, self.task)

    def _predict_prompt(self, image, prompt):
        import torch
        inputs = self.processor(text=prompt, images=image, return_tensors="pt").to(self.device)
        inputs = {k: v.to(dtype=self.dtype) if v.is_floating_point() else v
                  for k, v in inputs.items()}
        with torch.inference_mode():
            token_ids = self.model.generate(**inputs, max_new_tokens=1024,
                                            num_beams=3, do_sample=False)
        generated = self.processor.batch_decode(token_ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            generated, task=self.task, image_size=(image.width, image.height))[self.task]
        boxes = list(parsed.get("bboxes", []))
        labels = list(parsed.get("bboxes_labels", parsed.get("labels", [])))
        # Open vocabulary detection can return masks represented as polygons.
        # Keep one enclosing box per instance for the project's box-based metrics.
        for polygons, label in zip(parsed.get("polygons", []),
                                   parsed.get("polygons_labels", []), strict=True):
            xs = [x for polygon in polygons for x in polygon[::2]]
            ys = [y for polygon in polygons for y in polygon[1::2]]
            if xs and ys:
                boxes.append([min(xs), min(ys), max(xs), max(ys)])
                labels.append(label)
        return _clean(boxes, [None] * len(boxes), labels, self.max_det)


class Florence2OpenVocabulary(Florence2BaseFT):
    def __init__(self, device, prompts, max_det=100):
        terms = list(dict.fromkeys(prompt.strip() for prompt in prompts if prompt.strip()))
        if not terms:
            raise ValueError("Florence-2 open vocabulary detection requires at least one term in --prompts-file")
        super().__init__(device, max_det, task=FLORENCE_OPEN_VOCAB_TASK)
        self.terms = terms

    def predict(self, image):
        boxes, labels = [], []
        for term in self.terms:
            prediction = self._predict_prompt(image, self.task + term)
            boxes.extend(prediction["boxes"])
            labels.extend(prediction["labels"])
        return _clean(boxes, [None] * len(boxes), labels, self.max_det)


def make_model(name, device, prompts, max_det):
    if name == "yolo26n":
        return YOLO26(device, max_det)
    if name == "grounding_dino_tiny":
        return GroundingDINOTiny(device, prompts, max_det)
    if name == FLORENCE_FT_MODEL:
        return Florence2BaseFT(device, max_det)
    if name == FLORENCE_OPEN_VOCAB_MODEL:
        return Florence2OpenVocabulary(device, prompts, max_det)
    raise ValueError(f"Unsupported model: {name}")
