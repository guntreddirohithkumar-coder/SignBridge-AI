const video = document.getElementById("camera");
const canvas = document.getElementById("output");
const ctx = canvas.getContext("2d");

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const result = document.getElementById("result");

let camera = null;
let hands = null;
let lastPredictionTime = 0;
let isPredicting = false;
let letterAdded = false;
function updateStatus(message) {
    document.getElementById("detectionStatus").textContent = message;
}

async function initializeAI() {
    hands = new Hands({
        locateFile: (file) =>
            `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`
    });

    hands.setOptions({
        maxNumHands: 1,
        modelComplexity: 1,
        minDetectionConfidence: 0.7,
        minTrackingConfidence: 0.7
    });

    hands.onResults(onResults);
}

async function predictSign(landmarks) {
    if (isPredicting) return;

    isPredicting = true;

    try {
        const features = [];

        landmarks.forEach(point => {
            features.push(point.x, point.y, point.z);
        });

        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                landmarks: features
            })
        });

        if (!response.ok) {
            throw new Error("Prediction request failed");
        }

        const data = await response.json();

        if (data.prediction) {
    result.textContent = data.prediction;
    updateStatus("Recognized sign: " + data.prediction);

    if (!letterAdded) {
        const wordOutput = document.getElementById("wordOutput");

        if (wordOutput) {
            if (wordOutput.textContent === "Your word will appear here") {
                wordOutput.textContent = "";
            }

            wordOutput.textContent += data.prediction;
            letterAdded = true;
        }
    }
}

    } catch (error) {
        console.error(error);
        updateStatus("Prediction error. Check Flask server.");
    } finally {
        isPredicting = false;
    }
}

function onResults(data) {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (data.multiHandLandmarks &&
        data.multiHandLandmarks.length > 0) {

        const landmarks = data.multiHandLandmarks[0];

        drawConnectors(
            ctx, landmarks, HAND_CONNECTIONS,
            { color: "#48d9c0", lineWidth: 4 }
        );

        drawLandmarks(
            ctx, landmarks,
            { color: "#ffffff", lineWidth: 2, radius: 4 }
        );

        document.getElementById("cameraStatus").textContent =
            "Hand Detected";

        const now = Date.now();

        if (now - lastPredictionTime > 500) {
            lastPredictionTime = now;
            predictSign(landmarks);
        }

    } else {
    letterAdded = false;

    document.getElementById("cameraStatus").textContent = "Searching...";
    updateStatus("Show your hand in front of the camera.");
}
}

startBtn.addEventListener("click", async () => {
    try {
        if (!hands) {
            updateStatus("Loading AI hand detector...");
            await initializeAI();
        }

        video.style.display = "block";
        document.getElementById("cameraMessage").style.display = "none";

        camera = new Camera(video, {
            onFrame: async () => {
                await hands.send({ image: video });
            },
            width: 640,
            height: 480
        });

        await camera.start();

        document.getElementById("cameraStatus").textContent =
            "Camera Active";

    } catch (error) {
        console.error(error);
        updateStatus("Camera error. Check permission and internet connection.");
    }
});

stopBtn.addEventListener("click", () => {
    if (camera) {
        camera.stop();
        camera = null;
    }

    video.style.display = "none";
    document.getElementById("cameraMessage").style.display = "block";

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    document.getElementById("cameraStatus").textContent = "Camera Off";
    updateStatus("Camera stopped.");
});

document.getElementById("clearBtn").addEventListener("click", () => {
    result.textContent = "--";
    updateStatus("Result cleared.");
});

document.getElementById("speakBtn").addEventListener("click", () => {
    const wordOutput = document.getElementById("wordOutput");
    const text = wordOutput.textContent.trim();

    if (text !== "" && text !== "Your word will appear here") {
        speechSynthesis.cancel();

        const speech = new SpeechSynthesisUtterance(text);

        speech.lang = "en-US";
        speech.rate = 0.9;
        speech.pitch = 1;

        speechSynthesis.speak(speech);
    } else {
        updateStatus("Please build a word first.");
    }
});
document.getElementById("addSpaceBtn").addEventListener("click", () => {
    const wordOutput = document.getElementById("wordOutput");

    if (wordOutput.textContent !== "Your word will appear here") {
        wordOutput.textContent += " ";
    }
});

// Delete the last letter
document.getElementById("deleteLetterBtn").addEventListener("click", () => {
    const wordOutput = document.getElementById("wordOutput");

    if (wordOutput.textContent !== "Your word will appear here") {
        wordOutput.textContent = wordOutput.textContent.slice(0, -1);
    }
});

// Clear the complete word
document.getElementById("clearWordBtn").addEventListener("click", () => {
    document.getElementById("wordOutput").textContent =
        "Your word will appear here";
});