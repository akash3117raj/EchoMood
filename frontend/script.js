/* ── Config ──────────────────────────────────────────────────────────────── */
const API_URL = "http://localhost:5000";
const MAX_HISTORY = 5;

/* ── Emotion data ────────────────────────────────────────────────────────── */
const EMOTIONS = {
  neutral: {
    emoji: "😐",
    desc: "Calm and composed speech with no strong emotional signal detected.",
    sub: "Baseline",
    color: "#8a90b0",
    glow: "rgba(138,144,176,0.18)"
  },

  happy: {
    emoji: "😄",
    desc: "Energetic, high-pitched tone with positive vocal cues and brightness.",
    sub: "Positive",
    color: "#ffd166",
    glow: "rgba(255,209,102,0.22)"
  },

  sad: {
    emoji: "😢",
    desc: "Slow, low-energy speech with downward intonation and reduced effort.",
    sub: "Negative",
    color: "#74b3ff",
    glow: "rgba(116,179,255,0.22)"
  },

  angry: {
    emoji: "😠",
    desc: "Tense, high-energy speech with sharp peaks and aggressive vocal patterns.",
    sub: "Negative",
    color: "#ff6b6b",
    glow: "rgba(255,107,107,0.22)"
  },

  fearful: {
    emoji: "😨",
    desc: "Trembling, unsteady pitch with raised vocal tension and hesitation.",
    sub: "Negative",
    color: "#c77dff",
    glow: "rgba(199,125,255,0.22)"
  },

  disgust: {
    emoji: "🤢",
    desc: "Low, strained vocal quality with drawn-out vowels and tension.",
    sub: "Negative",
    color: "#6bcb77",
    glow: "rgba(107,203,119,0.18)"
  },

  surprised: {
    emoji: "😲",
    desc: "Sudden pitch rise and wide dynamic range indicating unexpected stimuli.",
    sub: "Mixed",
    color: "#f4a261",
    glow: "rgba(244,162,97,0.22)"
  },

  calm: {
    emoji: "😌",
    desc: "Steady, measured speech with smooth pitch contour and relaxed energy.",
    sub: "Positive",
    color: "#00f0c8",
    glow: "rgba(0,240,200,0.22)"
  }
};

/* ── State ───────────────────────────────────────────────────────────────── */
let audioBlob = null;
let audioFile = null;

let mediaRec = null;
let recChunks = [];

let recTimerInt = null;
let recSeconds = 0;

let analyserNode = null;
let audioCtx = null;

let lastResult = null;

let history = JSON.parse(
  localStorage.getItem("echomood_history") || "[]"
);

/* ── DOM refs ────────────────────────────────────────────────────────────── */

const dropZone = document.getElementById("drop-zone");
const fileInput = document.getElementById("file-input");
const fileChosen = document.getElementById("file-chosen");

const recordBtn = document.getElementById("record-btn");
const recordLabel = document.getElementById("record-label");
const recordTimer = document.getElementById("record-timer");
const recordHint = document.getElementById("record-hint");

const predictBtn = document.getElementById("predict-btn");

const result = document.getElementById("result");

const errorMsg = document.getElementById("error-msg");

const resultEmoji = document.getElementById("result-emoji");
const resultName = document.getElementById("result-name");
const resultConf = document.getElementById("result-conf");
const resultBadge = document.getElementById("result-badge");

const emotionDesc = document.getElementById("emotion-desc");

const confFill = document.getElementById("conf-fill");
const confPct = document.getElementById("conf-pct");

const breakdown = document.getElementById("breakdown");

const waveCanvas = document.getElementById("waveform");
const waveCtx = waveCanvas.getContext("2d");

const waveLabel = document.getElementById("waveform-label");

const audioInfoBar = document.getElementById("audio-info-bar");

const aibName = document.getElementById("aib-name");
const aibSize = document.getElementById("aib-size");
const aibType = document.getElementById("aib-type");

const copyBtn = document.getElementById("result-copy-btn");
const copyLabel = document.getElementById("copy-label");

const shareBtn = document.getElementById("result-share-btn");

const shareCanvas = document.getElementById("share-canvas");

const historySection = document.getElementById("history-section");
const historyList = document.getElementById("history-list");

const clearHistBtn = document.getElementById("clear-history-btn");

const emotionBgGlow = document.getElementById("emotion-bg-glow");
const emojiWrap = document.getElementById("emoji-wrap");

/* ── Build emotion legend ───────────────────────────────────────────────── */

const legendGrid = document.getElementById("legend-grid");

Object.entries(EMOTIONS).forEach(([name, data]) => {

  const item = document.createElement("div");

  item.className = "legend-item";

  item.innerHTML =
    '<span class="legend-emoji">' + data.emoji + '</span>' +
    '<div class="legend-info">' +
    '<span class="legend-name">' + name + '</span>' +
    '<span class="legend-sub">' + data.sub + '</span>' +
    '</div>';

  legendGrid.appendChild(item);
});

/* ── Background canvas ──────────────────────────────────────────────────── */

(function () {

  const c = document.getElementById("bg-canvas");

  const ctx = c.getContext("2d");

  function resize() {

    c.width = window.innerWidth;
    c.height = window.innerHeight;
  }

  resize();

  window.addEventListener("resize", resize);

  let t = 0;

  function draw() {

    t += 0.0025;

    ctx.clearRect(0, 0, c.width, c.height);

    const g = ctx.createRadialGradient(
      c.width * (.5 + Math.sin(t) * .07),
      c.height * .08,
      0,
      c.width * .5,
      c.height * .38,
      c.height * .65
    );

    g.addColorStop(0, "rgba(0,240,200,.11)");
    g.addColorStop(.45, "rgba(139,111,245,.055)");
    g.addColorStop(1, "rgba(0,0,0,0)");

    ctx.fillStyle = g;

    ctx.fillRect(0, 0, c.width, c.height);

    requestAnimationFrame(draw);
  }

  draw();

})();

/* ── Waveform idle ──────────────────────────────────────────────────────── */

let waveAnim = null;

function drawIdleWave() {

  const w = waveCanvas.width;
  const h = waveCanvas.height;

  waveCtx.clearRect(0, 0, w, h);

  const t = Date.now() / 1000;

  [
    [6, 9, 2, .28],
    [4, 5, 1.2, .1, .8]
  ].forEach(function (arr) {

    const freq = arr[0];
    const amp = arr[1];
    const spd = arr[2];
    const alpha = arr[3];
    const off = arr[4] || 0;

    waveCtx.beginPath();

    waveCtx.strokeStyle =
      "rgba(0,240,200," + alpha + ")";

    waveCtx.lineWidth = 1.5;

    for (let x = 0; x < w; x++) {

      const y =
        h / 2 +
        Math.sin(
          (x / w) * Math.PI * freq +
          t * spd +
          off
        ) *
        amp *
        Math.sin(x / w * Math.PI);

      if (x === 0) {
        waveCtx.moveTo(x, y);
      } else {
        waveCtx.lineTo(x, y);
      }
    }

    waveCtx.stroke();
  });

  waveAnim = requestAnimationFrame(drawIdleWave);
}

drawIdleWave();

/* ── Tabs ───────────────────────────────────────────────────────────────── */

document.querySelectorAll(".tab").forEach(function (tab) {

  tab.addEventListener("click", function () {

    document.querySelectorAll(".tab").forEach(function (t) {
      t.classList.remove("active");
    });

    document.querySelectorAll(".panel").forEach(function (p) {
      p.classList.remove("active");
    });

    tab.classList.add("active");

    document
      .getElementById("panel-" + tab.dataset.tab)
      .classList.add("active");

    audioBlob = null;
    audioFile = null;

    fileChosen.textContent = "";

    updatePredictBtn();

    hideResult();
    hideError();

    audioInfoBar.hidden = true;

    cancelAnimationFrame(waveAnim);

    waveLabel.textContent = "awaiting audio…";

    drawIdleWave();
  });
});

/* ── File upload ────────────────────────────────────────────────────────── */

fileInput.addEventListener("change", function (e) {

  if (e.target.files[0]) {
    handleFile(e.target.files[0]);
  }
});

dropZone.addEventListener("dragover", function (e) {

  e.preventDefault();

  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", function () {

  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", function (e) {

  e.preventDefault();

  dropZone.classList.remove("drag-over");

  if (e.dataTransfer.files[0]) {
    handleFile(e.dataTransfer.files[0]);
  }
});

function handleFile(f) {

  if (!f.type.startsWith("audio/")) {

    showError(
      "Please upload an audio file."
    );

    return;
  }

  audioFile = f;
  audioBlob = f;

  fileChosen.textContent =
    "✓ " + f.name;

  waveLabel.textContent =
    f.name;

  showAudioInfo(f);

  drawFileWaveform(f);

  updatePredictBtn();

  hideResult();
  hideError();
}

function showAudioInfo(f) {

  const kb = f.size / 1024;

  const ext =
    f.name.split(".").pop().toUpperCase();

  const maxLen = 24;

  aibName.textContent =
    f.name.length > maxLen
      ? f.name.slice(0, maxLen - 1) + "…"
      : f.name;

  aibSize.textContent =
    kb > 1024
      ? (kb / 1024).toFixed(1) + " MB"
      : kb.toFixed(1) + " KB";

  aibType.textContent = ext;

  audioInfoBar.hidden = false;
}

/* ── RECORDING FIXED VERSION ───────────────────────────────────────────── */

recordBtn.addEventListener("click", async function () {

  if (mediaRec && mediaRec.state === "recording") {

    mediaRec.stop();

    return;
  }

  try {

    hideError();

    const stream =
      await navigator.mediaDevices.getUserMedia({

        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true
        }
      });

    let mimeType = "";

    if (
      MediaRecorder.isTypeSupported(
        "audio/webm;codecs=opus"
      )
    ) {

      mimeType =
        "audio/webm;codecs=opus";

    } else if (

      MediaRecorder.isTypeSupported(
        "audio/ogg;codecs=opus"
      )

    ) {

      mimeType =
        "audio/ogg;codecs=opus";

    } else if (

      MediaRecorder.isTypeSupported(
        "audio/webm"
      )

    ) {

      mimeType = "audio/webm";
    }

    mediaRec = mimeType
      ? new MediaRecorder(stream, { mimeType })
      : new MediaRecorder(stream);

    recChunks = [];
    recSeconds = 0;

    audioCtx =
      new (
        window.AudioContext ||
        window.webkitAudioContext
      )();

    const source =
      audioCtx.createMediaStreamSource(stream);

    analyserNode =
      audioCtx.createAnalyser();

    analyserNode.fftSize = 1024;

    source.connect(analyserNode);

    cancelAnimationFrame(waveAnim);

    drawLiveWave();

    mediaRec.ondataavailable = function (e) {

      if (e.data && e.data.size > 0) {

        recChunks.push(e.data);

        console.log(
          "Chunk:",
          e.data.size
        );
      }
    };

    mediaRec.onstop = async function () {

      try {

        clearInterval(recTimerInt);

        stream.getTracks().forEach(track => {
          track.stop();
        });

        if (audioCtx) {
          await audioCtx.close();
        }

        cancelAnimationFrame(waveAnim);

        await new Promise(resolve =>
          setTimeout(resolve, 300)
        );

        if (!recChunks.length) {

          showError(
            "No audio recorded."
          );

          drawIdleWave();

          return;
        }

        const recMime =
          mediaRec.mimeType ||
          "audio/webm";

        const recExt =
          recMime.includes("ogg")
            ? "ogg"
            : "webm";

        audioBlob = new Blob(
          recChunks,
          { type: recMime }
        );

        console.log(
          "Blob:",
          audioBlob.size,
          audioBlob.type
        );

        if (audioBlob.size < 1000) {

          showError(
            "Recording too short."
          );

          drawIdleWave();

          return;
        }

        audioFile = new File(
          [audioBlob],
          "recording." + recExt,
          {
            type: recMime,
            lastModified: Date.now()
          }
        );

        waveLabel.textContent =
          "recorded · " +
          formatTime(recSeconds);

        showAudioInfo(audioFile);

        const reader =
          new FileReader();

        reader.onload = function (e) {

          const tmpCtx =
            new (
              window.AudioContext ||
              window.webkitAudioContext
            )();

          tmpCtx.decodeAudioData(

            e.target.result,

            function (buffer) {

              drawStaticWave(
                buffer.getChannelData(0)
              );

              tmpCtx.close();
            },

            function (err) {

              console.error(err);

              drawIdleWave();
            }
          );
        };

        reader.readAsArrayBuffer(audioBlob);

        recordBtn.classList.remove("recording");

        recordLabel.textContent =
          "Start Recording";

        recordHint.textContent =
          "Recording saved ✓";

        updatePredictBtn();

      } catch (err) {

        console.error(err);

        showError(
          "Failed to process recording."
        );
      }
    };

    mediaRec.start(250);

    console.log(
      "Recording started"
    );

    recordBtn.classList.add("recording");

    recordLabel.textContent =
      "Stop Recording";

    recordHint.textContent =
      "Recording…";

    recordTimer.textContent =
      "00:00";

    recTimerInt = setInterval(function () {

      recSeconds++;

      recordTimer.textContent =
        formatTime(recSeconds);

    }, 1000);

  } catch (err) {

    console.error(err);

    showError(
      "Microphone access denied."
    );
  }
});

/* ── Live waveform ─────────────────────────────────────────────────────── */

function drawLiveWave() {

  if (!analyserNode) return;

  const bufferLength =
    analyserNode.frequencyBinCount;

  const dataArray =
    new Uint8Array(bufferLength);

  analyserNode.getByteTimeDomainData(dataArray);

  const w = waveCanvas.width;
  const h = waveCanvas.height;

  waveCtx.clearRect(0, 0, w, h);

  waveCtx.beginPath();

  waveCtx.strokeStyle =
    "rgba(255,94,138,.95)";

  waveCtx.lineWidth = 1.5;

  waveCtx.shadowColor =
    "rgba(255,94,138,.45)";

  waveCtx.shadowBlur = 7;

  const sliceWidth =
    w / bufferLength;

  let x = 0;

  for (let i = 0; i < bufferLength; i++) {

    const v = dataArray[i] / 128.0;

    const y = v * (h / 2);

    if (i === 0) {
      waveCtx.moveTo(x, y);
    } else {
      waveCtx.lineTo(x, y);
    }

    x += sliceWidth;
  }

  waveCtx.stroke();

  waveCtx.shadowBlur = 0;

  waveAnim =
    requestAnimationFrame(drawLiveWave);
}

function formatTime(s) {

  return (
    String(Math.floor(s / 60))
      .padStart(2, "0") +
    ":" +
    String(s % 60)
      .padStart(2, "0")
  );
}