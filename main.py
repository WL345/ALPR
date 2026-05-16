import fast_alpr, time
from colored import Fore, Back, Style

# You can also initialize the ALPR with custom plate detection and OCR models.
alpr = fast_alpr.ALPR(
    detector_model="yolo-v9-t-384-license-plate-end2end",
    ocr_model="cct-xs-v2-global-model",
    ocr_device="cpu"
)


alpr_results: list[fast_alpr.ALPRResult] = alpr.predict("image.png")

for result in alpr_results:
    detection = result.detection
    ocr = result.ocr
    if ocr is None:
        print(f"{Fore.red}No text found.")
        break
    
    confidence: list[float] = ocr.confidence if isinstance(ocr.confidence, list) else [ocr.confidence]
    mean_confidence = sum(confidence) / len(confidence)
    
    print(f"{Fore.yellow}================================================={Style.reset}")
    print(f"{Fore.blue}Label: {Style.reset}{detection.label}")
    print(f"{Fore.blue}Text: {Style.reset}{ocr.text}")
    print(f"{Fore.blue}Confidence: {Style.reset}{round(mean_confidence * 100, 2)}%")
    if ocr.region and ocr.region_confidence:
        print(f"{Fore.yellow}-------------------------{Style.reset}")
        print(f"{Fore.blue}Region: {Style.reset}{ocr.region}")
        print(f"{Fore.blue}Region Confidence: {Style.reset}{round(ocr.region_confidence * 100, 2)}%")
print(f"{Fore.yellow}================================================={Style.reset}")
    