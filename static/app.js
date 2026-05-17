const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("file-input");
const previewSection = document.getElementById("preview-section");
const preview = document.getElementById("preview");
const resetBtn = document.getElementById("reset-btn");
const statusEl = document.getElementById("status");
const resultsEl = document.getElementById("results");
const predictionsList = document.getElementById("predictions-list");
const errorEl = document.getElementById("error");
const errorText = document.getElementById("error-text");

function show(el) { el.classList.remove("hidden"); }
function hide(el) { el.classList.add("hidden"); }

function resetUI() {
    hide(previewSection);
    hide(statusEl);
    hide(resultsEl);
    hide(errorEl);
    predictionsList.innerHTML = "";
    fileInput.value = "";
}

function showError(msg) {
    hide(statusEl);
    errorText.textContent = msg;
    show(errorEl);
}

async function handleFile(file) {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
        showError("Please upload an image file.");
        return;
    }

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        preview.src = e.target.result;
        show(previewSection);
    };
    reader.readAsDataURL(file);

    // Reset previous state
    hide(resultsEl);
    hide(errorEl);
    show(statusEl);

    // Upload
    const formData = new FormData();
    formData.append("file", file);

    try {
        const res = await fetch("/predict", { method: "POST", body: formData });
        const data = await res.json();
        if (!res.ok) {
            showError(data.detail || "Something went wrong.");
            return;
        }
        renderResults(data.predictions);
    } catch (err) {
        showError("Network error: " + err.message);
    }
}

function renderResults(predictions) {
    hide(statusEl);
    predictionsList.innerHTML = "";
    predictions.forEach((p) => {
        const li = document.createElement("li");
        li.className = "pred-item";
        li.innerHTML = `
            <div class="pred-header">
                <span class="pred-label">${p.label}</span>
                <span class="pred-confidence">${p.percent}%</span>
            </div>
            <div class="pred-bar">
                <div class="pred-bar-fill" style="width: ${p.percent}%"></div>
            </div>
        `;
        predictionsList.appendChild(li);
    });
    show(resultsEl);
}

// Events
fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

resetBtn.addEventListener("click", resetUI);

["dragenter", "dragover"].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropZone.classList.add("dragover");
    });
});

["dragleave", "drop"].forEach((ev) => {
    dropZone.addEventListener(ev, (e) => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
    });
});

dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer.files[0];
    handleFile(file);
});
