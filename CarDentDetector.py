import cv2
import math
import cvzone
from ultralytics import YOLO 

damage_pricing_mxn = {
    'Bodypanel-Dent':          {'min': 1500, 'max': 6000},
    'Front-Windscreen-Damage':{'min': 3500, 'max': 9000},
    'Headlight-Damage':        {'min': 1500, 'max': 5000},
    'Rear-windscreen-Damage': {'min': 3200, 'max': 8500},
    'RunningBoard-Dent':       {'min': 1000, 'max': 4000},
    'Sidemirror-Damage':       {'min': 800,  'max': 3500},
    'Signlight-Damage':        {'min': 500,  'max': 2000},
    'Taillight-Damage':        {'min': 1400, 'max': 4500},
    'bonnet-dent':             {'min': 2500, 'max': 9000},
    'boot-dent':               {'min': 2500, 'max': 9000},
    'doorouter-dent':          {'min': 2000, 'max': 8000},
    'fender-dent':             {'min': 1800, 'max': 7000},
    'front-bumper-dent':       {'min': 2000, 'max': 8000},
    'pillar-dent':             {'min': 1500, 'max': 6000},
    'quaterpanel-dent':        {'min': 2000, 'max': 8000},
    'rear-bumper-dent':        {'min': 2000, 'max': 8000},
    'roof-dent':               {'min': 2500, 'max': 10000},
}

LABOR_RATE_MXN_PER_HR = 550    # example from Mexico shop
IVA_RATE = 0.16                # typical IVA

def estimate_damage_cost_mxn(label, box_area, img_area):
    """
    Very simple cost estimate:
    - Uses bounding box area as proxy for severity
    - Interpolates between min/max part cost and labor hours
    """
    damage_fraction = box_area / img_area  # e.g. 0.02 = 2% of image
    # Clamp to [1%, 50%] to avoid crazy extremes
    damage_fraction = max(0.01, min(damage_fraction, 0.5))
    severity = damage_fraction / 0.5      # normalize to [0, 1]

    info = damage_pricing_mxn.get(label)
    if info is None:
        # Fallback generic body repair
        info = {'min': 1500, 'max': 6000}

    part_min = info['min']
    part_max = info['max']

    # Parts cost scales with severity
    parts_cost = part_min + severity * (part_max - part_min)

    # Labor hours also scale with severity in a simple way
    labor_hours_min = 1.0
    labor_hours_max = 5.0
    labor_hours = labor_hours_min + severity * (labor_hours_max - labor_hours_min)
    labor_cost = labor_hours * LABOR_RATE_MXN_PER_HR

    subtotal = parts_cost + labor_cost
    iva = subtotal * IVA_RATE
    total = subtotal + iva

    return total, severity

yolo_model = YOLO("Weights/best.pt")

class_labels = [
    'Bodypanel-Dent', 'Front-Windscreen-Damage', 'Headlight-Damage', 
    'Rear-windscreen-Damage', 'RunningBoard-Dent', 'Sidemirror-Damage', 
    'Signlight-Damage', 'Taillight-Damage', 'bonnet-dent', 'boot-dent', 
    'doorouter-dent', 'fender-dent', 'front-bumper-dent', 'pillar-dent', 
    'quaterpanel-dent', 'rear-bumper-dent', 'roof-dent'
]

# Load the image
image_path = "Media/dent1.jpeg"
img = cv2.imread(image_path)

img_h, img_w = img.shape[:2]
img_area = img_h * img_w

# Perform object detection
results = yolo_model(img)

total_claim_mxn = 0.0  # sum of all detected damages

# Loop through the detections and draw bounding boxes
for r in results:
    boxes = r.boxes
    for box in boxes:
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        w, h = x2 - x1, y2 - y1
        box_area = w * h
        
        conf = math.ceil((box.conf[0] * 100)) / 100
        cls = int(box.cls[0])
        label = class_labels[cls]

        if conf > 0.3:
            # Draw bounding box and label
            cvzone.cornerRect(img, (x1, y1, w, h), t=2)

            # ---- NEW: cost estimate for this detection ----
            est_cost_mxn, severity = estimate_damage_cost_mxn(label, box_area, img_area)
            total_claim_mxn += est_cost_mxn

            # Show label + confidence + approximate cost on image
            text = f'{label} {conf} | ~{int(est_cost_mxn)} MXN'
            cvzone.putTextRect(
                img, text, (x1, y1 - 10),
                scale=0.7, thickness=1, colorR=(255, 0, 0)
            )

            # Also print to console for debugging
            print(
                f'Detected: {label} | conf={conf} | '
                f'severity≈{severity:.2f} | est_cost≈{est_cost_mxn:.2f} MXN'
            )

print(f'\nEstimated TOTAL CLAIM: ~{total_claim_mxn:.2f} MXN')

# Display the image with detections
cv2.imshow("Image", img)

# Close window when 'q' button is pressed
while True:
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()
cv2.waitKey(1)
