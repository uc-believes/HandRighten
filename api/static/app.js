(() => {
  "use strict";

  const SUPPORTED_EXT = new Set([".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif", ".pdf"]);
  const FUN_LOADING_MESSAGES = [
    "Squinting happily at your page…",
    "Catching every little letter…",
    "Almost there, brewing clean text…",
    "Reading between the sunny lines…",
  ];

  // Elements
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("fileInput");
  const dropEmpty = document.getElementById("dropEmpty");
  const dropPreview = document.getElementById("dropPreview");
  const previewImg = document.getElementById("previewImg");
  const pdfBadge = document.getElementById("pdfBadge");
  const removeFileBtn = document.getElementById("removeFileBtn");
  const fileMeta = document.getElementById("fileMeta");
  const extractBtn = document.getElementById("extractBtn");
  const extractBtnText = document.getElementById("extractBtnText");
  const btnSpinner = document.getElementById("btnSpinner");

  const resultText = document.getElementById("resultText");
  const moodMsg = document.getElementById("moodMsg");
  const copyBtn = document.getElementById("copyBtn");
  const downloadBtn = document.getElementById("downloadBtn");
  const resultStats = document.getElementById("resultStats");
  const statLines = document.getElementById("statLines");
  const statConf = document.getElementById("statConf");
  const statTime = document.getElementById("statTime");
  const errorBanner = document.getElementById("errorBanner");
  const toast = document.getElementById("toast");
  const confettiLayer = document.getElementById("confettiLayer");

  const langSelect = document.getElementById("langSelect");
  const preprocessToggle = document.getElementById("preprocessToggle");
  const preprocessWrap = document.getElementById("preprocessWrap");
  const modeButtons = Array.from(document.querySelectorAll(".seg-btn"));

  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");

  // Music elements
  const musicWidget = document.getElementById("musicWidget");
  const musicToggleBtn = document.getElementById("musicToggleBtn");
  const musicToggleLabel = document.getElementById("musicToggleLabel");
  const musicMenuBtn = document.getElementById("musicMenuBtn");
  const musicPopover = document.getElementById("musicPopover");
  const trackButtons = Array.from(document.querySelectorAll(".track-btn"));
  const volumeSlider = document.getElementById("volumeSlider");

  let selectedFile = null;
  let previewUrl = null;
  let activeMode = "general";
  let loadingTimer = null;
  let toastTimer = null;

  /* -------------------------------------------------------------------------- */
  /* Helpers                                                                    */
  /* -------------------------------------------------------------------------- */
  function showToast(message) {
    toast.textContent = message;
    toast.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.add("hidden"), 2200);
  }

  function showError(message) {
    errorBanner.textContent = message;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function formatBytes(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function getExtension(filename) {
    const idx = (filename || "").lastIndexOf(".");
    return idx >= 0 ? filename.slice(idx).toLowerCase() : "";
  }

  function sanitizeBaseName(filename) {
    const base = (filename || "handrighten-result")
      .replace(/\.[^.]+$/, "")
      .replace(/[^a-zA-Z0-9_-]+/g, "_")
      .replace(/^_+|_+$/g, "")
      .slice(0, 48);
    return base || "handrighten-result";
  }

  function burstConfetti() {
    const colors = ["#FFC83D", "#FF7A1A", "#F04E37", "#E63946", "#FFE072"];
    const originX = window.innerWidth * 0.65;
    const originY = window.innerHeight * 0.35;
    for (let i = 0; i < 20; i++) {
      const dot = document.createElement("span");
      dot.className = "confetti-dot";
      const angle = (Math.PI * 2 * i) / 20 + Math.random() * 0.25;
      const dist = 70 + Math.random() * 140;
      dot.style.left = `${originX}px`;
      dot.style.top = `${originY}px`;
      dot.style.background = colors[i % colors.length];
      dot.style.setProperty("--dx", `${Math.cos(angle) * dist}px`);
      dot.style.setProperty("--dy", `${Math.sin(angle) * dist + 40}px`);
      confettiLayer.appendChild(dot);
      setTimeout(() => dot.remove(), 1150);
    }
  }

  function updateActionButtons() {
    const hasText = resultText.value.trim().length > 0;
    copyBtn.disabled = !hasText;
    downloadBtn.disabled = !hasText;
  }

  /* -------------------------------------------------------------------------- */
  /* Health Check                                                               */
  /* -------------------------------------------------------------------------- */
  async function checkHealth() {
    try {
      const res = await fetch("/health");
      if (!res.ok) throw new Error("Offline");
      const data = await res.json();
      statusDot.className = "status-dot online";
      statusText.textContent = data.gpu_available ? "Ready · GPU" : "Ready";
    } catch {
      statusDot.className = "status-dot offline";
      statusText.textContent = "Server offline";
    }
  }

  /* -------------------------------------------------------------------------- */
  /* Mode & Controls                                                            */
  /* -------------------------------------------------------------------------- */
  modeButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      activeMode = btn.dataset.mode;
      modeButtons.forEach((b) => {
        const isActive = b === btn;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-checked", String(isActive));
      });
      preprocessWrap.classList.toggle("disabled", activeMode === "handwriting");
    });
  });

  /* -------------------------------------------------------------------------- */
  /* File Selection, Drag & Drop, Paste                                         */
  /* -------------------------------------------------------------------------- */
  function clearFile() {
    selectedFile = null;
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    fileInput.value = "";
    previewImg.src = "";
    previewImg.classList.add("hidden");
    pdfBadge.classList.add("hidden");
    dropPreview.classList.add("hidden");
    dropEmpty.classList.remove("hidden");
    fileMeta.textContent = "No file chosen yet";
    extractBtn.disabled = true;
    clearError();
  }

  function setFile(file) {
    if (!file) return;
    const ext = getExtension(file.name) || (file.type === "application/pdf" ? ".pdf" : ".png");
    if (!SUPPORTED_EXT.has(ext)) {
      showError(`Unsupported file (${ext || "unknown"}). Please drop PNG, JPG, WEBP, BMP, TIFF, or PDF.`);
      return;
    }
    clearError();
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    selectedFile = file;

    const isPdf = ext === ".pdf" || file.type === "application/pdf";
    dropEmpty.classList.add("hidden");
    dropPreview.classList.remove("hidden");

    if (isPdf) {
      previewImg.classList.add("hidden");
      pdfBadge.classList.remove("hidden");
    } else {
      pdfBadge.classList.add("hidden");
      previewUrl = URL.createObjectURL(file);
      previewImg.src = previewUrl;
      previewImg.classList.remove("hidden");
    }

    fileMeta.textContent = `${file.name || "pasted-image.png"} · ${formatBytes(file.size)}`;
    fileMeta.title = file.name || "pasted-image.png";
    extractBtn.disabled = false;
    moodMsg.textContent = "Looks great! Hit Extract Text.";
  }

  dropzone.addEventListener("click", (e) => {
    if (e.target.closest("#removeFileBtn")) return;
    fileInput.click();
  });

  dropzone.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && !e.target.closest("#removeFileBtn")) {
      e.preventDefault();
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setFile(fileInput.files[0]);
    }
  });

  removeFileBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    clearFile();
  });

  ["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });

  dropzone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) setFile(file);
  });

  // Paste image directly from clipboard
  window.addEventListener("paste", (e) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        const blob = item.getAsFile();
        if (blob) {
          const ext = blob.type.split("/")[1] || "png";
          const pasted = new File([blob], `pasted-image.${ext}`, { type: blob.type });
          setFile(pasted);
          showToast("Image pasted!");
          break;
        }
      }
    }
  });

  /* -------------------------------------------------------------------------- */
  /* OCR Extraction                                                             */
  /* -------------------------------------------------------------------------- */
  function setLoading(isLoading) {
    extractBtn.disabled = isLoading || !selectedFile;
    btnSpinner.classList.toggle("hidden", !isLoading);
    if (isLoading) {
      let idx = 0;
      extractBtnText.textContent = "Reading…";
      moodMsg.textContent = FUN_LOADING_MESSAGES[0];
      loadingTimer = setInterval(() => {
        idx = (idx + 1) % FUN_LOADING_MESSAGES.length;
        moodMsg.textContent = FUN_LOADING_MESSAGES[idx];
      }, 2800);
    } else {
      clearInterval(loadingTimer);
      extractBtnText.textContent = "Extract Text";
    }
  }

  extractBtn.addEventListener("click", async () => {
    if (!selectedFile) return;
    clearError();
    setLoading(true);
    resultStats.classList.add("hidden");

    const ext = getExtension(selectedFile.name);
    const isPdf = ext === ".pdf" || selectedFile.type === "application/pdf";
    const endpoint = isPdf ? "/ocr/pdf" : "/ocr/image";

    const formData = new FormData();
    formData.append("file", selectedFile);
    formData.append("language", langSelect.value);
    formData.append("include_boxes", "false");
    if (!isPdf) {
      formData.append("mode", activeMode);
      formData.append("preprocess", String(preprocessToggle.checked));
    }

    const start = performance.now();
    try {
      const res = await fetch(endpoint, { method: "POST", body: formData });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Server returned ${res.status}`);
      }

      const elapsedSec = ((performance.now() - start) / 1000).toFixed(1);
      const pageBlocks = [];
      let totalLines = 0;
      let confSum = 0;
      let confCount = 0;

      (data.pages || []).forEach((page) => {
        const lines = (page.lines || []).map((l) => l.text).filter(Boolean);
        totalLines += lines.length;
        (page.lines || []).forEach((l) => {
          if (typeof l.confidence === "number") {
            confSum += l.confidence;
            confCount += 1;
          }
        });
        if (lines.length) pageBlocks.push(lines.join("\n"));
      });

      const finalText = pageBlocks.join("\n\n---\n\n");
      resultText.value = finalText;
      updateActionButtons();

      statLines.textContent = `${totalLines} ${totalLines === 1 ? "line" : "lines"}`;
      if (activeMode === "handwriting") {
        statConf.textContent = "TrOCR";
      } else if (confCount > 0) {
        statConf.textContent = `${Math.round((confSum / confCount) * 100)}% conf`;
      } else {
        statConf.textContent = "No text";
      }
      statTime.textContent = `${elapsedSec}s`;
      resultStats.classList.remove("hidden");

      if (finalText.trim()) {
        moodMsg.textContent = "All done! Fresh & clean.";
        burstConfetti();
      } else {
        moodMsg.textContent = "Hmm, no text spotted on that one.";
      }
    } catch (err) {
      showError(err.message || "Something went wrong while reading the file.");
      moodMsg.textContent = "Oops — try another image or mode.";
    } finally {
      setLoading(false);
    }
  });

  /* -------------------------------------------------------------------------- */
  /* Copy & Download                                                            */
  /* -------------------------------------------------------------------------- */
  resultText.addEventListener("input", updateActionButtons);

  copyBtn.addEventListener("click", async () => {
    const text = resultText.value;
    if (!text.trim()) return;
    try {
      await navigator.clipboard.writeText(text);
      showToast("Copied to clipboard!");
    } catch {
      resultText.select();
      document.execCommand("copy");
      showToast("Copied!");
    }
  });

  downloadBtn.addEventListener("click", () => {
    const text = resultText.value;
    if (!text.trim()) return;
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${sanitizeBaseName(selectedFile?.name)}.txt`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    showToast("Downloaded .txt!");
  });

  /* -------------------------------------------------------------------------- */
  /* Cute Web Audio API Cozy Music Synthesizer (100% offline, zero MP3 needed!) */
  /* -------------------------------------------------------------------------- */
  const TRACKS = {
    sunny: {
      tempoMs: 360,
      type: "triangle",
      decay: 0.55,
      notes: [
        523.25, 659.25, 783.99, 1046.5, 783.99, 659.25,
        587.33, 783.99, 880.0, 1174.66, 880.0, 783.99,
        659.25, 783.99, 987.77, 1318.51, 987.77, 783.99,
        523.25, 659.25, 783.99, 987.77, 783.99, 659.25,
      ],
    },
    citrus: {
      tempoMs: 300,
      type: "sine",
      decay: 0.42,
      notes: [
        392.0, 523.25, 659.25, 587.33, 523.25, 659.25, 783.99, 0,
        440.0, 587.33, 783.99, 659.25, 523.25, 440.0, 523.25, 0,
        392.0, 523.25, 659.25, 783.99, 880.0, 783.99, 659.25, 587.33,
        523.25, 659.25, 523.25, 392.0, 523.25, 0, 0, 0,
      ],
    },
    cozy: {
      tempoMs: 720,
      type: "sine",
      decay: 1.35,
      chords: [
        [261.63, 329.63, 392.0, 493.88],
        [220.0, 261.63, 329.63, 392.0],
        [174.61, 220.0, 261.63, 329.63],
        [196.0, 246.94, 293.66, 392.0],
      ],
    },
  };

  let audioCtx = null;
  let masterGain = null;
  let isPlaying = false;
  let currentTrack = "sunny";
  let stepIndex = 0;
  let musicTimer = null;

  function ensureAudio() {
    if (!audioCtx) {
      const AudioContextCls = window.AudioContext || window.webkitAudioContext;
      audioCtx = new AudioContextCls();
      masterGain = audioCtx.createGain();
      masterGain.gain.value = (Number(volumeSlider.value) / 100) * 0.22;
      masterGain.connect(audioCtx.destination);
    }
    if (audioCtx.state === "suspended") {
      audioCtx.resume();
    }
  }

  function playTone(freq, type, duration) {
    if (!freq || !audioCtx || !masterGain) return;
    const now = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const env = audioCtx.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);

    env.gain.setValueAtTime(0.0001, now);
    env.gain.linearRampToValueAtTime(0.35, now + 0.025);
    env.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    osc.connect(env);
    env.connect(masterGain);
    osc.start(now);
    osc.stop(now + duration + 0.04);
  }

  function tickMusic() {
    const track = TRACKS[currentTrack];
    if (track.chords) {
      const chord = track.chords[stepIndex % track.chords.length];
      chord.forEach((freq, i) => {
        setTimeout(() => playTone(freq, track.type, track.decay), i * 38);
      });
    } else {
      const freq = track.notes[stepIndex % track.notes.length];
      playTone(freq, track.type, track.decay);
    }
    stepIndex += 1;
  }

  function startMusic() {
    ensureAudio();
    stopMusicTimer();
    isPlaying = true;
    stepIndex = 0;
    musicToggleBtn.setAttribute("aria-pressed", "true");
    musicToggleLabel.textContent = "Playing";
    tickMusic();
    musicTimer = setInterval(tickMusic, TRACKS[currentTrack].tempoMs);
  }

  function stopMusicTimer() {
    if (musicTimer) {
      clearInterval(musicTimer);
      musicTimer = null;
    }
  }

  function stopMusic() {
    stopMusicTimer();
    isPlaying = false;
    musicToggleBtn.setAttribute("aria-pressed", "false");
    musicToggleLabel.textContent = "Music";
  }

  musicToggleBtn.addEventListener("click", () => {
    if (isPlaying) {
      stopMusic();
    } else {
      startMusic();
    }
  });

  musicMenuBtn.addEventListener("click", () => {
    const open = musicPopover.classList.toggle("hidden") === false;
    musicMenuBtn.setAttribute("aria-expanded", String(open));
  });

  trackButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      currentTrack = btn.dataset.track;
      trackButtons.forEach((b) => b.classList.toggle("active", b === btn));
      if (isPlaying) {
        startMusic();
      }
      showToast(`Tune: ${btn.textContent.trim()}`);
    });
  });

  volumeSlider.addEventListener("input", () => {
    if (masterGain && audioCtx) {
      masterGain.gain.setTargetAtTime(
        (Number(volumeSlider.value) / 100) * 0.22,
        audioCtx.currentTime,
        0.04
      );
    }
  });

  document.addEventListener("click", (e) => {
    if (!musicWidget.contains(e.target) && !musicPopover.classList.contains("hidden")) {
      musicPopover.classList.add("hidden");
      musicMenuBtn.setAttribute("aria-expanded", "false");
    }
  });

  // Boot
  checkHealth();
})();
