const charts = {};

function createChart(id, label, color) {
  const ctx = document.getElementById(id);
  if (!ctx) return null;
  return new Chart(ctx, {
    type: "line",
    data: {
      labels: [],
      datasets: [{
        label: label,
        data: [],
        borderColor: color,
        backgroundColor: color + "1a",
        fill: true,
        borderWidth: 2,
        pointRadius: 0,
        tension: 0.25
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { display: false } },
      scales: {
        x: { ticks: { maxTicksLimit: 6 } },
        y: { beginAtZero: false }
      }
    }
  });
}

charts.t = createChart("tempChart", "Temperature (°C)", "#f97316");
charts.c = createChart("currentChart", "Current (A)", "#0ea5e9");
charts.a = createChart("accelChart", "Acceleration (m/s²)", "#8b5cf6");
charts.g = createChart("gyroChart", "Gyroscope (rad/s)", "#10b981");

const set = (id, v) => {
  const el = document.getElementById(id);
  if (el) el.textContent = v;
};

const fmt = (v, n = 2) => {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  return Number(v).toFixed(n);
};

const esc = (s) => String(s || "—")
  .replaceAll("&", "&amp;")
  .replaceAll("<", "&lt;")
  .replaceAll(">", "&gt;");

function draw(ch, rows, key) {
  if (!ch) return;
  const q = rows.slice(-40);
  ch.data.labels = q.map(x => new Date(x.timestamp).toLocaleTimeString());
  ch.data.datasets[0].data = q.map(x => Number(x[key]));
  ch.update("none");
}

function renderProbabilities(probs) {
  const container = document.getElementById("probBars");
  if (!container) return;
  const entries = Object.entries(probs || {});
  if (entries.length === 0) {
    container.innerHTML = `<div class="prob-empty">Waiting for supervised probabilities...</div>`;
    return;
  }
  entries.sort((a, b) => b[1] - a[1]);
  container.innerHTML = entries.map(([cls, val]) => {
    const pct = Math.round(val * 100);
    let barCls = "ok";
    if (cls.includes("OVERLOAD") || cls.includes("BEARING") || cls.includes("OVERHEAT")) barCls = "fault";
    else if (cls.includes("EARLY") || cls.includes("WARNING")) barCls = "warn";
    return `<div class="prob-row">
      <span class="prob-label">${esc(cls)}</span>
      <div class="prob-track"><div class="prob-fill ${barCls}" style="width:${pct}%"></div></div>
      <span class="prob-pct">${pct}%</span>
    </div>`;
  }).join("");
}

let serialRunning = false;

async function refresh() {
  try {
    const res = await fetch("/api/latest", { cache: "no-store" });
    const d = await res.json();

    const dot = document.getElementById("dot");
    const isOnline = d.connected || d.serial_running;
    dot.classList.toggle("online", isOnline);
    set(
      "connectionText",
      d.serial_running
        ? "USB Serial Connected"
        : d.connected
          ? "ESP32 Wi-Fi Stream Active"
          : d.has_data
            ? "Idle (historical data loaded)"
            : "Waiting for ESP32"
    );

    if (d.local_ip) {
      set("serverUrl", `http://${d.local_ip}:5000/sensor`);
    }

    set("modelMessage", d.model_message || "No model loaded");
    set("datasetSource", "Training Dataset: " + (d.dataset_source || "Unknown"));
    set("predictionType", "Analysis Mode: " + (d.model_type || "rules"));

    set("serialStatusText", "Status: " + (d.serial_status || "Disconnected"));
    serialRunning = !!d.serial_running;
    const btnSerial = document.getElementById("btnSerial");
    if (btnSerial) {
      btnSerial.textContent = serialRunning ? "Disconnect USB" : "Connect USB";
      btnSerial.className = serialRunning ? "btn btn-danger" : "btn btn-primary";
    }

    const r = d.latest || {};
    if (!r.timestamp) return;

    // Update Status banner & class
    const statusSection = document.querySelector(".status");
    set("prediction", r.prediction || "—");

    if (statusSection) {
      statusSection.classList.remove("normal", "caution", "warning");
      const p = String(r.prediction).toUpperCase();
      if (p.includes("NORMAL") || p.includes("MOTOR_OFF")) {
        statusSection.classList.add("normal");
      } else if (p.includes("EARLY")) {
        statusSection.classList.add("caution");
      } else {
        statusSection.classList.add("warning");
      }
    }

    // Predictive Maintenance panel updates
    const predMeta = d.predictive || {};
    if (predMeta.health_score !== undefined) {
      const hs = Number(predMeta.health_score);
      set("healthScore", hs.toFixed(1) + "%");
      set("failureRisk", fmt(predMeta.failure_risk, 1) + "%");
      const hBar = document.getElementById("healthBar");
      if (hBar) {
        hBar.style.width = Math.max(0, Math.min(100, hs)) + "%";
        hBar.style.background = hs >= 75 ? "#10b981" : (hs >= 45 ? "#f59e0b" : "#ef4444");
      }
      set("isoStatus", "Isolation Forest: " + (predMeta.iso_anomaly ? "⚠️ Anomaly" : "Normal"));
      set("forecastStatus", predMeta.forecast_status || "—");
      set("forecastDetail", predMeta.forecast_detail || "");
      set("expectedCurrent", fmt(predMeta.expected_current, 3) + " A");
      set("actualCurrentCompare", fmt(r.current, 3) + " A");
      const slope = Number(predMeta.temp_slope_per_min || 0);
      set("tempSlope", (slope >= 0 ? "+" : "") + slope.toFixed(1) + " °C/min");
      set("vibRate", fmt(predMeta.vibration_rate, 0) + "%");
      renderProbabilities(predMeta.probabilities);
    }

    set("lastSeen", new Date(r.timestamp).toLocaleTimeString());
    set("temperature", fmt(r.temperature));
    set("humidity", fmt(r.humidity));
    set("current", fmt(r.current, 3));
    set("acceleration", fmt(r.acceleration));
    set("vibration", Number(r.vibration) ? "DETECTED" : "None");
    set("motor", Number(r.motor_running) ? "RUNNING" : "STOPPED");
    set("speed", "PWM: " + r.motor_speed + " / 255");

    const rows = d.history || [];
    draw(charts.t, rows, "temperature");
    draw(charts.c, rows, "current");
    draw(charts.a, rows, "acceleration");
    draw(charts.g, rows, "gyroscope");

    const tbody = document.getElementById("recentRows");
    if (tbody && rows.length > 0) {
      tbody.innerHTML = rows.slice(-10).reverse().map(x => {
        const pred = String(x.prediction || "—");
        const isFault = pred.includes("FAULT") || pred.includes("OVERLOAD") || pred.includes("OVERHEAT") || pred.includes("WARNING") || pred.includes("ANOMALY");
        const isCaution = pred.includes("EARLY");
        const tagClass = isCaution ? "caution" : (isFault ? "warn" : (pred.includes("NORMAL") ? "" : "caution"));
        return `<tr>
          <td>${new Date(x.timestamp).toLocaleTimeString()}</td>
          <td>${fmt(x.temperature)}</td>
          <td>${fmt(x.current, 3)}</td>
          <td>${fmt(x.acceleration)}</td>
          <td>${Number(x.vibration) ? "⚠️ Triggered" : "Normal"}</td>
          <td>${Number(x.motor_running) ? "Running (" + x.motor_speed + ")" : "Stopped"}</td>
          <td><span class="tag ${tagClass}">${esc(pred)}</span></td>
        </tr>`;
      }).join("");
    }
  } catch (e) {
    set("connectionText", "Dashboard server disconnected");
    document.getElementById("dot").classList.remove("online");
  }
}

// ========== USB SERIAL CONTROLS ==========
function isUsbUartPort(p) {
  const desc = (p.description || "").toUpperCase();
  const hwid = (p.hwid || "").toUpperCase();
  if (desc.includes("BLUETOOTH") || hwid.includes("BTHENUM")) return false;
  return desc.includes("CP210") || desc.includes("CH340") || desc.includes("UART") || desc.includes("USB") || desc.includes("FTDI") || desc.includes("SILICON");
}

async function loadSerialPorts() {
  try {
    const res = await fetch("/api/serial/ports");
    const d = await res.json();
    const sel = document.getElementById("portSelect");
    if (!sel) return;
    sel.innerHTML = "";
    if (d.ports && d.ports.length > 0) {
      const sorted = [...d.ports].sort((a, b) => Number(isUsbUartPort(b)) - Number(isUsbUartPort(a)));
      sorted.forEach(p => {
        const opt = document.createElement("option");
        opt.value = p.device;
        const tag = isUsbUartPort(p) ? " [ESP32 USB]" : "";
        opt.textContent = `${p.device} (${p.description || "Serial"})${tag}`;
        sel.appendChild(opt);
      });
      const usbPort = sorted.find(isUsbUartPort);
      if (usbPort) {
        sel.value = usbPort.device;
      }
    } else {
      const opt = document.createElement("option");
      opt.value = "COM5";
      opt.textContent = "No USB COM ports detected";
      sel.appendChild(opt);
    }
  } catch (e) {
    console.error("Failed to fetch ports", e);
  }
}

async function toggleSerial() {
  const sel = document.getElementById("portSelect");
  const port = sel ? sel.value : "COM5";
  const action = serialRunning ? "disconnect" : "connect";
  try {
    const res = await fetch("/api/serial/toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, port })
    });
    const d = await res.json();
    if (!d.ok && d.error) {
      alert("Serial Bridge: " + d.error);
    }
    refresh();
  } catch (e) {
    alert("Request error: " + e.message);
  }
}

async function sendCmd(cmd) {
  try {
    const res = await fetch("/api/serial/command", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cmd })
    });
    const d = await res.json();
    if (!d.ok && d.error) {
      alert(d.error);
    }
  } catch (e) {
    alert("Command error: " + e.message);
  }
}

async function simulate(condition) {
  try {
    await fetch("/api/simulate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ condition })
    });
    refresh();
  } catch (e) {
    console.error("Sim error", e);
  }
}

loadSerialPorts();
refresh();
setInterval(refresh, 1000);
