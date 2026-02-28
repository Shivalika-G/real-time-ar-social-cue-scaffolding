import cv2
from fer import FER
import numpy as np
import time
import pathlib
from tkinter import Tk, Toplevel, Label, Button, Frame, filedialog, messagebox
from PIL import Image, ImageTk

# Initialize the emotion detector
detector = FER()

# Open a connection to the webcam
cap = cv2.VideoCapture(0)

# Global variables
paused = False
video_source = "live"  # 'live', 'saved_image', 'saved_video', or 'stopped'
video_cap = None       # For handling saved videos
current_frame = None   # To store the current frame for saving
saved_image = None     # For displaying a loaded image (static)


def _safe_release_video_cap():
    """Release saved video capture if any."""
    global video_cap
    if video_cap is not None:
        try:
            video_cap.release()
        except Exception:
            pass
    video_cap = None


def update_frame():
    global paused, current_frame, video_source, video_cap, saved_image

    if paused:
        return

    frame = None
    ret = False

    # Acquire frame depending on source
    if video_source == "live":
        if not cap.isOpened():
            cap.open(0)
        ret, frame = cap.read()

    elif video_source == "saved_image":
        frame = saved_image
        ret = frame is not None

    elif video_source == "saved_video":
        if video_cap is not None:
            ret, frame = video_cap.read()
        else:
            ret, frame = False, None

    else:
        # 'stopped'
        return

    # Handle end-of-stream / failures
    if not ret or frame is None:
        if video_source == "saved_video":
            _safe_release_video_cap()
            video_source = "live"
            if not cap.isOpened():
                cap.open(0)
            root.after(30, update_frame)
        return

    current_frame = frame.copy()  # Store the current frame

    # Resize the frame to fit the Tkinter window
    # (Tk can report 1px sizes at startup; clamp to avoid resize errors)
    video_width = max(2, int(video_label.winfo_width() or 640))
    video_height = max(2, int(video_label.winfo_height() or 480))
    black_width = max(2, int(black_label.winfo_width() or 640))
    black_height = max(2, int(black_label.winfo_height() or 480))

    frame_resized = cv2.resize(frame, (video_width, video_height))

    # Create a black image for the text window with the desired size
    black_canvas = np.zeros((black_height, black_width, 3), dtype=np.uint8)

    # Detect emotions in the frame
    emotions = detector.detect_emotions(frame)

    if emotions:
        # Process the first detected face
        emotion = emotions[0]
        (x, y, w, h) = emotion["box"]
        emotion_scores = emotion["emotions"]

        # Find the emotion with the highest confidence
        dominant_emotion = max(emotion_scores, key=emotion_scores.get)
        confidence_score = float(emotion_scores[dominant_emotion])

        # Define font scale, thickness, and spacing
        font_scale = 1.5
        thickness = 4
        line_spacing = 40  # Space between the emotion name and confidence score

        # Shift the text position to the right side of the bounding box
        text_x = int(x + w)  # Shift to the X Axis
        text_y = int(y + h)  # Start to the Y Axis

        # Draw the highest confidence emotion and its score on the live feed (black text)
        emotion_text = f"{dominant_emotion.upper()}"
        confidence_text = f"Conf: {confidence_score:.2f}"
        live_text_color = (0, 0, 0)  # Black color for live feed

        cv2.putText(
            frame_resized,
            emotion_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            live_text_color,
            thickness,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame_resized,
            confidence_text,
            (text_x, text_y + line_spacing),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            live_text_color,
            thickness,
            cv2.LINE_AA,
        )

        # Draw the highest confidence emotion and its score on the black window (white text)
        black_text_color = (255, 255, 255)  # White color for black window

        cv2.putText(
            black_canvas,
            emotion_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            black_text_color,
            thickness,
            cv2.LINE_AA,
        )
        cv2.putText(
            black_canvas,
            confidence_text,
            (text_x, text_y + line_spacing),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            black_text_color,
            thickness,
            cv2.LINE_AA,
        )

    # Convert frames to Tkinter format
    frame_image = Image.fromarray(cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB))
    black_image = Image.fromarray(cv2.cvtColor(black_canvas, cv2.COLOR_BGR2RGB))

    # Update Tkinter labels
    video_photo = ImageTk.PhotoImage(frame_image)
    black_photo = ImageTk.PhotoImage(black_image)

    video_label.config(image=video_photo)
    video_label.image = video_photo

    black_label.config(image=black_photo)
    black_label.image = black_photo

    # Update frames
    root.after(30, update_frame)


def toggle_pause():
    global paused
    paused = not paused
    if not paused:
        update_frame()  # Resume updating frames


def save_frame():
    global current_frame
    if current_frame is None:
        messagebox.showinfo("Save", "No frame available to save yet.")
        return

    # Save into outputs/ for cleanliness
    out_dir = pathlib.Path("outputs")
    out_dir.mkdir(exist_ok=True)

    # Use a real timestamp for unique filenames
    timestamp = time.time_ns()
    filename_original = out_dir / f"frame_{timestamp}.png"
    filename_emotion = out_dir / f"frame_emotion_{timestamp}.png"

    # Save the original frame
    cv2.imwrite(str(filename_original), current_frame)

    # Create a black image for saving the frame with emotion text
    black_canvas = np.zeros_like(current_frame)

    # Detect emotions in the frame
    emotions = detector.detect_emotions(current_frame)

    if emotions:
        # Process the first detected face
        emotion = emotions[0]
        (x, y, w, h) = emotion["box"]
        emotion_scores = emotion["emotions"]

        # Find the emotion with the highest confidence
        dominant_emotion = max(emotion_scores, key=emotion_scores.get)
        confidence_score = float(emotion_scores[dominant_emotion])

        # Define font scale, thickness, and offset for the text position
        font_scale = 1.5
        thickness = 4
        offset = 10        # Additional space below the bounding box
        line_spacing = 30  # Space between the emotion name and confidence score

        # Draw the highest confidence emotion and its score on the black window (white text)
        emotion_text = f"{dominant_emotion.upper()}"
        confidence_text = f"(Conf: {confidence_score:.2f})"
        black_text_color = (255, 255, 255)  # White color for black window

        cv2.putText(
            black_canvas,
            emotion_text,
            (int(x), int(y + h + offset)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            black_text_color,
            thickness,
            cv2.LINE_AA,
        )
        cv2.putText(
            black_canvas,
            confidence_text,
            (int(x), int(y + h + offset + line_spacing)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            black_text_color,
            thickness,
            cv2.LINE_AA,
        )

    # Save the frame with emotion text
    cv2.imwrite(str(filename_emotion), black_canvas)
    messagebox.showinfo(
        "Save",
        f"Saved:\n- {filename_original}\n- {filename_emotion}",
    )


def load_image():
    global video_source, video_cap, current_frame, saved_image

    file_path = filedialog.askopenfilename(
        filetypes=[
            ("Image Files", "*.png;*.jpg;*.jpeg"),
            ("Video Files", "*.mp4;*.avi"),
            ("All Files", "*.*"),
        ]
    )
    if not file_path:
        return

    # Always release any previously opened saved video
    _safe_release_video_cap()

    lower = file_path.lower()
    if lower.endswith((".png", ".jpg", ".jpeg")):
        image = cv2.imread(file_path)
        if image is None:
            messagebox.showerror("Load", "Could not read the selected image.")
            return

        video_source = "saved_image"
        saved_image = image
        current_frame = image.copy()
        update_frame()

    elif lower.endswith((".mp4", ".avi")):
        video_source = "saved_video"
        video_cap = cv2.VideoCapture(file_path)
        if not video_cap.isOpened():
            _safe_release_video_cap()
            messagebox.showerror("Load", "Could not open the selected video.")
            video_source = "live"
            return
        current_frame = None
        saved_image = None
        update_frame()

    else:
        messagebox.showerror("Load", "Unsupported file type.")


def start_live_feed():
    global video_source, saved_image

    video_source = "live"
    saved_image = None
    _safe_release_video_cap()

    if not cap.isOpened():
        cap.open(0)

    update_frame()


def stop_live_feed():
    global video_source

    video_source = "stopped"
    if cap.isOpened():
        cap.release()
    _safe_release_video_cap()


def on_closing():
    stop_live_feed()
    cv2.destroyAllWindows()
    root.destroy()


# Create main Tkinter window
root = Tk()
root.title("Emotion Detection")
root.geometry("600x100")  # Size of the main window

# Create control buttons
control_frame = Frame(root)
control_frame.pack(pady=20)

pause_button = Button(control_frame, text="Pause", command=toggle_pause)
pause_button.pack(side="left", padx=10)

play_button = Button(control_frame, text="Play", command=toggle_pause)
play_button.pack(side="left", padx=10)

save_button = Button(control_frame, text="Save", command=save_frame)
save_button.pack(side="left", padx=10)

load_button = Button(control_frame, text="Load Image/Video", command=load_image)
load_button.pack(side="left", padx=10)

start_button = Button(control_frame, text="Start Live Feed", command=start_live_feed)
start_button.pack(side="left", padx=10)

stop_button = Button(control_frame, text="Stop Live Feed", command=stop_live_feed)
stop_button.pack(side="left", padx=10)

# Create separate window for live feed
video_window = Toplevel(root)
video_window.title("Live Feed")
video_window.geometry("640x480")

video_label = Label(video_window)
video_label.pack(fill="both", expand=True)

# Create separate window for black background feed
black_window = Toplevel(root)
black_window.title("Black Background Feed")
black_window.geometry("640x480")

black_label = Label(black_window)
black_label.pack(fill="both", expand=True)

root.protocol("WM_DELETE_WINDOW", on_closing)

# Start the video feed
update_frame()
root.mainloop()

# Final cleanup (safe to call even after on_closing)
_safe_release_video_cap()
if cap.isOpened():
    cap.release()
cv2.destroyAllWindows()