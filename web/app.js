const dropZone = document.getElementById("dropZone");
const fileInput = document.getElementById("fileInput");
const selectedFilesEl = document.getElementById("selectedFiles");
const runBtn = document.getElementById("runBtn");
const progressWrap = document.getElementById("progressWrap");
const progressBar = document.getElementById("progressBar");
const progressText = document.getElementById("progressText");
const errorBox = document.getElementById("errorBox");
const resultsRoot = document.getElementById("resultsRoot");
const deviceBadge = document.getElementById("deviceBadge");

let currentFiles = [];
let busy = false;
function clearReport() {
  resultsRoot.classList.add("hidden");
  progressWrap.classList.add("hidden");
  progressBar.style.width = "0%";
  progressText.textContent = "Đang chuẩn bị…";
  errorBox.classList.add("hidden");
  const video = document.getElementById("resultVideo");
  video.pause();
  video.removeAttribute("src");
  video.load();
}
function lockForm(value) {
  busy = value;
  fileInput.disabled = value;
  runBtn.disabled = value || !currentFiles.length;
  dropZone.classList.toggle("locked",value);
}

const GRADE_LABELS = {
  HANG_DAC_BIET: "HẠNG ĐẶC BIỆT",
  HANG_I: "HẠNG I",
  HANG_II: "HẠNG II",
  LOAI: "LOẠI",
  TACH_RIENG: "TÁCH RIÊNG",
  CAN_KIEM_TRA_LAI: "CẦN KIỂM TRA LẠI",
};

const MODE_LABELS = {
  video_360: "Video 360°",
  image_folder_360: "Bộ ảnh đa góc 360°",
  single_image: "Ảnh tĩnh (1 góc)",
};

const DEFECT_VI = {
  "gay gai": "Gãy gai",
  "nam moc": "Nấm mốc",
  "rep sap": "Rệp sáp",
  "thoi hong": "Thối hỏng",
};

async function checkHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.rotation) {
      document.getElementById("clockHint").textContent =
        `Một trái mỗi video · ${data.rotation.turn_seconds.toLocaleString("vi-VN")} giây/vòng · ${data.rotation.speed_deg_s}°/giây.`;
    }
    const dev = (data.device || "cpu").toUpperCase();
    deviceBadge.textContent = `Sẵn sàng · Thiết bị: ${dev}`;
    deviceBadge.classList.add("pill-ok");
  } catch (e) {
    deviceBadge.textContent = "Mất kết nối máy chủ";
  }
}
checkHealth();

function setFiles(fileList) {
  if (busy) return;
  clearReport();
  if (location.search) history.replaceState(null, "", location.pathname);
  currentFiles = Array.from(fileList || []).sort((a,b) => a.name.localeCompare(b.name,"vi",{numeric:true}));
  const order = document.getElementById("orderList");
  order.replaceChildren(...currentFiles.map(f => {
    const li = document.createElement("li");
    li.textContent = f.name;
    return li;
  }));
  document.getElementById("orderDetails").classList.toggle("hidden",currentFiles.length<2);
  errorBox.classList.add("hidden");
  if (!currentFiles.length) {
    selectedFilesEl.classList.add("hidden");
    runBtn.disabled = true;
    return;
  }
  selectedFilesEl.innerHTML = "";
  currentFiles.slice(0, 6).forEach((f) => {
    const chip = document.createElement("span");
    chip.className = "file-chip";
    const mb = (f.size / (1024 * 1024)).toFixed(2);
    chip.textContent = `${f.name} (${mb} MB)`;
    selectedFilesEl.appendChild(chip);
  });
  if (currentFiles.length > 6) {
    const more = document.createElement("span");
    more.className = "file-chip";
    more.textContent = `+${currentFiles.length - 6} tệp nữa`;
    selectedFilesEl.appendChild(more);
  }
  selectedFilesEl.classList.remove("hidden");
  runBtn.disabled = false;
}

dropZone.addEventListener("click", () => { if (!busy) fileInput.click(); });
fileInput.addEventListener("change", (e) => setFiles(e.target.files));
dropZone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropZone.classList.add("dragover");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
dropZone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropZone.classList.remove("dragover");
  setFiles(e.dataTransfer.files);
});

function uploadSingleFile(jobId, file, onProgress) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const url = `/api/upload?job_id=${encodeURIComponent(jobId)}&filename=${encodeURIComponent(file.name)}`;
    xhr.open("POST", url);
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        onProgress(ev.loaded / ev.total);
      }
    };
    xhr.onload = () => {
      try {
        const data = JSON.parse(xhr.responseText);
        if (xhr.status >= 200 && xhr.status < 300 && data.ok) resolve(data);
        else reject(new Error(data.error || `Tải lên thất bại (HTTP ${xhr.status})`));
      } catch {
        reject(new Error(`Phản hồi không hợp lệ (HTTP ${xhr.status})`));
      }
    };
    xhr.onerror = () => reject(new Error("Lỗi kết nối khi tải tệp lên máy chủ."));
    xhr.send(file);
  });
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

runBtn.addEventListener("click", async () => {
  if (busy || !currentFiles.length) return;
  clearReport();
  const files = [...currentFiles];
  if (files.length>1 && files.some(f => !/\.(jpg|jpeg|bmp|png|webp|tiff?)$/i.test(f.name)))
    return showError("Chọn một video hoặc một bộ ảnh cùng một trái.");
  const jobId = `job_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
  const payload = {job_id: jobId};
  progressWrap.classList.remove("hidden");
  lockForm(true);
  try {
    for (const [i,file] of files.entries()) {
      await uploadSingleFile(jobId, file, (frac) => {
        progressBar.style.width = Math.round(((i+frac)/files.length)*45) + "%";
        progressText.textContent = `Đang tải (${i+1}/${files.length}) · ${file.name}`;
      });
    }
    progressBar.style.width = "60%";
    progressText.textContent = "Đang phân tích và tổng hợp kết quả…";
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      throw new Error(data.error || "Xử lý AI thất bại.");
    }

    progressBar.style.width = "100%";
    progressText.textContent = "Hoàn tất nhận dạng 3 mô hình!";
    renderResults(data);
    if (data.report.tracking) history.replaceState(null, "", "?video="+encodeURIComponent(data.job_id));
  } catch (err) {
    clearReport();
    showError(err.message || String(err));
  } finally {
    lockForm(false);
  }
});

function buildPolarSVG(clusters) {
  const cx = 92, cy = 92, r = 68;
  let dots = "";
  (clusters || []).forEach((c) => {
    const rad = ((c.angle_deg - 90) * Math.PI) / 180;
    const x = (cx + r * Math.cos(rad)).toFixed(1);
    const y = (cy + r * Math.sin(rad)).toFixed(1);
    const lx = (cx + (r - 19) * Math.cos(rad)).toFixed(1);
    const ly = (cy + (r - 19) * Math.sin(rad)).toFixed(1);
    dots += `
      <line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="rgba(6,182,212,0.4)" stroke-width="1.5" />
      <circle cx="${x}" cy="${y}" r="7" fill="#06b6d4" stroke="#083344" stroke-width="2" />
      <text x="${lx}" y="${ly}" fill="#cffafe" font-size="10" text-anchor="middle" dominant-baseline="central">#${c.cluster_id}</text>
    `;
  });
  return `
    <svg width="184" height="184" viewBox="0 0 184 184" aria-label="Biểu đồ góc hộc 360 độ">
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="rgba(6,182,212,0.06)" stroke="#334155" stroke-width="1.5" stroke-dasharray="4 4" />
      <circle cx="${cx}" cy="${cy}" r="${r * 0.5}" fill="none" stroke="#1e293b" stroke-width="1" />
      <text x="${cx}" y="13" fill="#94a3b8" font-size="10" text-anchor="middle">0°</text>
      <text x="172" y="${cy + 3}" fill="#94a3b8" font-size="10" text-anchor="middle">90°</text>
      <text x="${cx}" y="178" fill="#94a3b8" font-size="10" text-anchor="middle">180°</text>
      <text x="14" y="${cy + 3}" fill="#94a3b8" font-size="10" text-anchor="middle">270°</text>
      ${dots}
      <circle cx="${cx}" cy="${cy}" r="3.5" fill="#94a3b8" />
    </svg>
  `;
}

function renderResults(data) {
  const r = data.report;
  const single = r.input_mode === "single_image";
  const finalVideo = r.input_mode === "video_360" && !!r.decision_rule;
  const displayedGrade = finalVideo ? r.grade : r.preliminary_grade || (single ? "CAN_KIEM_TRA_LAI" : r.grade);
  const reasons = !finalVideo && (single || r.preliminary_grade) && r.preliminary_reasons?.length ? r.preliminary_reasons : r.reasons;
  const hasFruit = !!r.size?.valid_views;
  const coverage = r.coverage || {};
  const pct = r.defects?.total_defect_pct;
  const angular = r.defects?.area_method === "angular_consensus_hsv";
  const hasPending = r.tracking?.tracks.some(t => t.id.startsWith("D") && t.status === "tentative");
  const unconfirmedOnly = angular && hasPending && r.tracking.confirmed_defects === 0;
  const measured = hasFruit && Number.isFinite(pct);
  const times = r.latency_ms;
  const info = single ? [`Có kết quả sau ${times.decision_ms} ms`] : [`${coverage.valid_views}/${coverage.total_views} mốc có trái`,
                `${coverage.distinct_views} góc phân biệt`, `Có quyết định sau ${times.decision_ms} ms`];
  if (r.video_codec) info.push(`Codec ${r.video_codec} · xuất video ${times.render_video_ms} ms`);
  document.getElementById("coverageInfo").textContent = info.join(" · ");
  resultsRoot.classList.remove("hidden");

  // 1) Banner kết quả cuối cùng
  const finalCard = document.getElementById("finalCard");
  const gradeBadge = document.getElementById("finalGradeBadge");
  finalCard.classList.remove("grade-reject", "grade-warn");
  gradeBadge.classList.remove("is-reject", "is-warn");

  document.getElementById("gradeScope").textContent = single
    ? "HẠNG SƠ BỘ THEO GÓC CHỤP · QUY TẮC NỘI BỘ"
    : finalVideo ? "QUYẾT ĐỊNH PHÂN LOẠI · QUY TẮC NỘI BỘ"
    : r.preliminary_grade ? "PHIÊN CŨ · HẠNG SƠ BỘ"
    : "ĐÁNH GIÁ NGOẠI QUAN 360° · QUY TẮC NỘI BỘ";
  document.getElementById("wholeFruitNote").classList.toggle("hidden", !single || !hasFruit);
  gradeBadge.textContent = single && displayedGrade === "LOAI"
    ? "KHÔNG ĐẠT Ở GÓC NÀY"
    : (!finalVideo && r.grade_ceiling ? "GIỚI HẠN CŨ · " : "") + (GRADE_LABELS[displayedGrade] || displayedGrade);
  if (displayedGrade === "LOAI") {
    finalCard.classList.add("grade-reject");
    gradeBadge.classList.add("is-reject");
  } else if (displayedGrade === "CAN_KIEM_TRA_LAI" || displayedGrade === "TACH_RIENG" || (!finalVideo && r.grade_ceiling)) {
    finalCard.classList.add("grade-warn");
    gradeBadge.classList.add("is-warn");
  }

  document.getElementById("finalSizeBadge").textContent = single
    ? `Cỡ tương đối trên ảnh · ${r.size_tier || "N/A"}`
    : `${r.size?.calibrated ? "Cỡ trái" : "Cỡ tương đối"} · ${r.size_tier || "N/A"}`;
  document.getElementById("statMode").textContent = MODE_LABELS[r.input_mode] || r.input_mode;
  document.getElementById("statLatency").textContent = `${Math.round(r.latency_ms?.total_ms || 0)} ms`;
  document.getElementById("statLoculeLabel").textContent = single ? "Hộc nhìn thấy" : "Tổng hộc ước tính";
  const total = r.locules?.locule_count;
  document.getElementById("statLocules").textContent = !hasFruit || !r.locules ? "Chưa đánh giá" :
    single ? `${r.locules.visible_max_in_single_view} hộc` :
    total > 0 ? `${total} hộc` : "Chưa đủ dữ liệu";
  document.getElementById("statDefectLabel").textContent = angular ? "Vùng lỗi ước tính" : "Vùng hộp lỗi";
  document.getElementById("statDefect").textContent =
    unconfirmedOnly ? "Chưa xác nhận" : angular && r.defects.unmeasured_labels.length ? "Chưa đo đủ" :
    measured ? `${pct.toFixed(2)}%` : "Chưa đánh giá";

  const reasonsEl = document.getElementById("finalReasons");
  reasonsEl.replaceChildren(...(reasons || []).map(reason => {
    const li = document.createElement("li");
    li.textContent = reason;
    return li;
  }));

  document.getElementById("reviewTitle").textContent = finalVideo
    ? "Cảnh báo kỹ thuật" : "Cảnh báo cần đối chiếu";
  const alerts = r.review_alerts || [];
  document.getElementById("reviewBox").classList.toggle("hidden", !alerts.length);
  document.getElementById("reviewAlerts").replaceChildren(...alerts.map(message => {
    const li = document.createElement("li");
    li.textContent = message;
    return li;
  }));
  const warnEl = document.getElementById("finalWarnings");
  if (r.warnings && r.warnings.length) {
    warnEl.textContent = "Lưu ý · " + r.warnings.join(" • ");
    warnEl.classList.remove("hidden");
  } else {
    warnEl.classList.add("hidden");
  }

  // 2) Video / Ảnh nhận dạng 3 màu trực tiếp
  const videoEl = document.getElementById("resultVideo");
  const imgEl = document.getElementById("resultImage");
  const dlMedia = document.getElementById("downloadMediaBtn");
  const dlStrip = document.getElementById("downloadStripBtn");
  const dlJson = document.getElementById("downloadJsonBtn");
  const stripDetails = document.getElementById("stripDetails");
  const stripImg = document.getElementById("stripImage");

  const bust = `?t=${Date.now()}`;
  if (data.media_type === "video" && data.media_url) {
    imgEl.classList.add("hidden");
    videoEl.classList.remove("hidden");
    videoEl.src = data.media_url + bust;
    videoEl.load();
    dlMedia.href = data.media_url;
    dlMedia.textContent = "Tải Video Nhận Dạng (.mp4)";
    dlMedia.classList.remove("hidden");
  } else if (data.media_url) {
    videoEl.pause();
    videoEl.removeAttribute("src");
    videoEl.classList.add("hidden");
    imgEl.src = data.media_url + bust;
    imgEl.classList.remove("hidden");
    dlMedia.href = data.media_url;
    dlMedia.textContent = "Tải Ảnh Nhận Dạng (.jpg)";
    dlMedia.classList.remove("hidden");
  }

  const clips = document.getElementById("reviewClips");
  clips.replaceChildren();
  if (alerts.length && r.tracking?.eligible) {
    const bestByLabel = new Map();
    for (const track of r.tracking.tracks) {
      if (track.status !== "tentative" || !track.id.startsWith("D")) continue;
      for (const obs of track.observations) {
        if ((bestByLabel.get(track.label)?.confidence ?? -1) < obs.confidence) {
          bestByLabel.set(track.label, obs);
        }
      }
    }
    for (const [label, obs] of bestByLabel) {
      const button = document.createElement("button");
      button.className = "track-id";
      button.type = "button";
      button.textContent = `Xem nghi vấn · ${DEFECT_VI[label] || label} · Khung ${obs.frame+1}`;
      button.onclick = () => seekObservation(videoEl, obs.frame, r.tracking.fps);
      clips.append(button);
    }
  }
  renderTracks(document.getElementById("videoTracks"), videoEl, r);
  if (data.strip_url) {
    stripImg.src = data.strip_url + bust;
    stripDetails.classList.remove("hidden");
    dlStrip.href = data.strip_url;
    dlStrip.classList.remove("hidden");
  } else {
    stripDetails.classList.add("hidden");
    dlStrip.classList.add("hidden");
  }

  if (data.json_url) {
    dlJson.href = data.json_url;
    dlJson.classList.remove("hidden");
  }

  // 3) Thẻ Model 1 — Kích thước
  document.getElementById("m1Latency").textContent = `${r.latency_ms?.size_ms ?? 0} ms`;
  const m1Body = document.getElementById("m1Body");
  if (!r.size) {
    m1Body.innerHTML = `<p class="muted">Không phát hiện thấy trái sầu riêng (<code>durian</code>) trên các khung hình.</p>`;
  } else {
    const s = r.size;
    const hVal = s.calibrated ? `${s.height_mm} mm` : `${s.height_px} px`;
    const dmaxVal = s.calibrated ? `${s.d_max_mm} mm` : `${s.d_max_px} px`;
    const dminVal = s.calibrated ? `${s.d_min_mm} mm` : `${s.d_min_px} px`;
    const volVal = !s.calibrated ? "Chưa hiệu chuẩn" : s.volume_cm3 == null ? "Chưa đủ góc" : `${s.volume_cm3} cm³`;
    m1Body.innerHTML = `
      <div class="big-metric">
        <span class="num" style="color:var(--m1)">Size ${s.size_tier}</span>
        <span class="unit">(${s.valid_views}/${s.total_views} góc hợp lệ · conf ${(s.mean_confidence * 100).toFixed(1)}%)</span>
      </div>
      <div class="kv-grid">
        <div class="kv-box"><span>Chiều cao (H)</span><strong>${hVal}</strong></div>
        <div class="kv-box"><span>Thể tích ước lượng</span><strong>${volVal}</strong></div>
        <div class="kv-box"><span>${coverage.eligible ? "Đường kính lớn" : "Bề rộng quan sát"}</span><strong>${dmaxVal}</strong></div>
        <div class="kv-box"><span>Đường kính nhỏ</span><strong>${coverage.eligible ? dminVal : "Chưa đủ góc"}</strong></div>
      </div>
    `;
  }

  // 4) Thẻ Model 2 — Đếm hộc
  document.getElementById("m2Latency").textContent = `${r.latency_ms?.locule_ms ?? 0} ms`;
  const m2Body = document.getElementById("m2Body");
  if (!hasFruit || !r.locules) {
    m2Body.innerHTML = `<p class="muted">Chưa có dữ liệu đếm hộc.</p>`;
  } else {
    const l = r.locules;
    const is360 = l.locule_count > 0;
    const mainNum = is360 ? l.locule_count : single ? l.visible_max_in_single_view : "—";
    const unitTxt = is360
      ? `hộc ước tính trên toàn trái · độ tin cậy trung bình của hộp ${(l.mean_confidence * 100).toFixed(1)}%`
      : single ? "hộc nhìn thấy trên ảnh" : "Chưa đủ dữ liệu để tính tổng hộc toàn trái";

    let clusterHtml = "";
    if (is360 && l.clusters && l.clusters.length) {
      const rows = l.clusters
        .map(
          (c) => `
          <tr>
            <td>${r.tracking ? "H"+String(c.cluster_id).padStart(2,"0") : "#"+c.cluster_id}</td>
            <td>${c.angle_deg}°</td>
            <td>${c.observations} ${r.tracking ? "khung" : "góc"}</td>
            <td>${(c.mean_confidence * 100).toFixed(0)}%</td>
          </tr>`
        )
        .join("");
      clusterHtml = `
        <div class="polar-wrap">${buildPolarSVG(l.clusters)}</div>
        <table class="mini-table">
          <thead><tr><th>ID</th><th>Góc thân trái</th><th>Quan sát</th><th>Conf</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    } else if (is360) {
      clusterHtml = `<p class="muted">Không ghi nhận cụm hộc nào nằm trong vùng trái.</p>`;
    }
    m2Body.innerHTML = `
      <div class="big-metric">
        <span class="num" style="color:var(--m2)">${mainNum}</span>
        <span class="unit">${unitTxt}</span>
      </div>
      ${clusterHtml}
    `;
  }

  // 5) Thẻ Model 3 — Khuyết điểm
  document.getElementById("m3Latency").textContent = `${r.latency_ms?.defect_ms ?? 0} ms`;
  const m3Body = document.getElementById("m3Body");
  if (!r.defects || (!hasFruit && !r.defects.evidence?.length)) {
    m3Body.innerHTML = `<p class="muted">Chưa đánh giá được khuyết tật do chưa xác định được trái.</p>`;
  } else {
    const d = r.defects;
    const barPct = measured ? Math.max(0,Math.min(100,pct)) : 0;
    const alerts = (d.evidence || []).filter(a => ["thoi hong","nam moc"].includes(a.label));
    const groups = new Map();
    for (const a of alerts) {
      const key = a.track_id || a.label;
      const entry = groups.get(key) || {label:a.label, peak:0, frames:new Set(), id:a.track_id};
      entry.frames.add(a.frame);
      entry.peak = Math.max(entry.peak,a.confidence);
      groups.set(key,entry);
    }
    const severeHtml = groups.size
      ? Array.from(groups.values()).map(a => {
          const t = r.tracking?.tracks.find(x => x.id === a.id);
          const strong = d.severe_labels_triggered.includes(a.label) && (!t || t.status === "confirmed" || t.status === "preview");
          return `<div class="${strong ? "tag-bad" : "track-info"}">${strong ? "Cảnh báo" : "Nghi ngờ"} · ${DEFECT_VI[a.label]} ${a.id || ""} · ${a.frames.size} khung · cao nhất ${(100*a.peak).toFixed(1)}%${strong ? "" : " · chưa đủ căn cứ loại"}</div>`;
        }).join("")
      : `<p class="muted">Chưa ghi nhận thối hoặc mốc ở vùng quan sát được.</p>`;
    let tableHtml = "";
    if (d.by_class && d.by_class.length) {
      const rows = d.by_class
        .map(
          (c) => `
          <tr>
            <td><strong>${DEFECT_VI[c.label] || c.label}</strong></td>
            <td>${r.tracking && !r.tracking.eligible ? "Chưa chốt" : c.unique_instances+(angular ? " ID" : " vết")}</td>
            <td>${measured && Number.isFinite(c.area_pct) && (!angular || c.unique_instances > 0) && !d.unmeasured_labels.includes(c.label) ? c.area_pct.toFixed(2)+"%" : "—"}</td>
            <td>${c.views_seen} khung</td>
            <td>${(c.max_confidence * 100).toFixed(0)}%</td>
          </tr>`
        )
        .join("");
      tableHtml = `
        <table class="mini-table">
          <thead><tr><th>Loại lỗi</th><th>${r.tracking ? "Đạt ngưỡng" : "Số vết"}</th><th>${angular ? "Ước tính" : "Vùng hộp"}</th><th>Khung thấy</th><th>Conf</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>
      `;
    }

    const n = r.tracking?.confirmed_defects;
    const pending = r.tracking?.tracks.filter(t=>t.id.startsWith("D") && t.status==="tentative").length || 0;
    const headline = n != null ? `${n} ID` : measured ? pct.toFixed(2)+"%" : "Chưa đánh giá";
    const areaText = unconfirmedOnly ? "" : measured ? ` · ${angular ? "vùng ước tính" : "vùng hộp"} ${pct.toFixed(2)}%` : " · chưa đo đủ diện tích";
    const detail = n != null ? `đạt ngưỡng${pending ? " · "+pending+" ID nghi ngờ" : ""}${areaText}` : measured ? "tỷ lệ vùng hộp lỗi trên ảnh" : "";
    const reference = angular && n > 0 && Number.isFinite(d.box_union_pct)
      ? `<p class="muted">Các hộp chiếm ${d.box_union_pct.toFixed(2)}% vùng ảnh đo. Chỉ phần có thêm bằng chứng hình ảnh được dùng để ước tính diện tích lỗi.</p>` : "";
    m3Body.innerHTML = `
      <div class="big-metric">
        <span class="num" style="color:var(--m3)">${headline}</span>
        <span class="unit">${detail}</span>
      </div>
      <div class="meter-track ${measured ? "" : "hidden"}"><div class="meter-fill" style="width:${barPct}%"></div></div>
      ${severeHtml}
      ${tableHtml}
      ${reference}
    `;
  }

  resultsRoot.scrollIntoView({ behavior: "smooth", block: "start" });
}

function seekObservation(video, frame, fps) {
  video.pause();
  const seek = () => { video.currentTime = (frame + .25) / fps; };
  if (video.readyState) seek();
  else video.addEventListener("loadedmetadata", seek, {once:true});
  video.scrollIntoView({behavior:"smooth", block:"center"});
}

function renderTracks(root, video, report) {
  const t = report.tracking;
  root.replaceChildren();
  root.classList.toggle("hidden", !t);
  if (!t) return;
  const element = (tag, title, cls) => {
    const el = document.createElement(tag);
    el.textContent = title;
    if (cls) el.className = cls;
    return el;
  };
  const seconds = t.duration_s.toLocaleString("vi-VN", {maximumFractionDigits:3});
  const uncertain = t.tracks.filter(row => row.status === "tentative").length;
  const stats = t.eligible
    ? `${t.confirmed_locules} hộc ước tính trên toàn trái · ${t.confirmed_defects} ID lỗi đạt ngưỡng · ${uncertain} ID chờ kiểm tra`
    : "Chỉ xem thử ID · Chưa chốt số lượng toàn trái";
  root.append(element("h3", stats, t.eligible ? "track-heading" : "track-heading warning"));
  root.append(element("div", `${seconds} s · ${report.frame_count} khung · ${t.fps.toFixed(2)} FPS · Góc theo giả định ${t.speed_deg_s}°/s · Vỏ dịch sang ${t.direction > 0 ? "phải" : "trái"}`, "muted"));
  if (!t.eligible) root.append(element("p", report.coverage.reasons.join(" "), "track-note"));
  for (const pair of t.reconciled || []) {
    const where = pair.overlap_frame != null ? ` Hộp trùng tại khung ${pair.overlap_frame+1} có điểm ${(100*pair.discarded_conf).toFixed(1)}%.` : "";
    root.append(element("p", "Hai ID cùng quỹ đạo qua vạch được tính là một hộc." + where, "track-info"));
  }
  if (!t.timing_ok) root.append(element("p","Sai thời lượng hoặc mốc thời gian. Chỉ nối ID giữa các khung gần nhau, không ghép hai đầu video.", "muted"));
  if (!t.tracks.length) {
    root.append(element("p", "Chưa có hộp hộc hoặc khuyết tật để theo dõi.", "muted"));
    return;
  }
  root.append(element("p", "H là hộc, D là khuyết tật. Nét đứt là ID chưa tính. Chấm xanh đánh dấu tâm YOLO gốc để xét qua hai vạch vàng. Bấm vào từng ID để tua đến khung qua vạch hoặc khung rõ nhất.", "muted"));
  const wrapper = element("div", "", "track-wrap");
  const table = element("table", "", "mini-table track-table");
  const header = table.createTHead().insertRow();
  for (const title of ["ID","Loại","Góc trên vỏ*","Số khung","Qua vạch","Trạng thái","Đầu – cuối vòng"]) {
    header.append(element("th", title));
  }
  const body = table.createTBody();
  const rows = [...t.tracks].sort((a,b) => Number(a.status==="tentative") - Number(b.status==="tentative"));
  for (const row of rows) {
    const tr = body.insertRow();
    const best = row.observations.reduce((a,b) => a.confidence >= b.confidence ? a : b);
    const frame = row.crossing_frame ?? best.frame;
    const btn = element("button", row.id, row.id.startsWith("H") ? "track-id" : "track-id defect");
    btn.type = "button";
    btn.title = `Tua tới khung ${frame+1}`;
    btn.onclick = () => {
      seekObservation(video, frame, t.fps);
      wrapper.querySelectorAll(".selected").forEach(el=>el.classList.remove("selected"));
      tr.classList.add("selected");
    };
    tr.insertCell().append(btn);
    tr.insertCell().textContent = DEFECT_VI[row.label] || "Hộc";
    tr.insertCell().textContent = t.timing_ok ? row.angle_deg.toFixed(1)+"°" : "—";
    tr.insertCell().textContent = row.hits;
    tr.insertCell().textContent = row.crossing_frame == null ? "—" : "Khung "+(row.crossing_frame+1);
    const status = tr.insertCell();
    status.className = row.status;
    status.textContent = {preview:"Xem thử", confirmed:"Đã xác nhận", tentative:"Chờ kiểm tra"}[row.status];
    tr.insertCell().textContent = row.joined_seam ? "Đã nối ID" : "—";
  }
  if (uncertain) {
    const lbl = element("button", "Xem thêm "+uncertain+" ID chưa tính", "btn-secondary");
    lbl.type = "button";
    const pending = [...body.rows].filter((tr,i) => rows[i].status === "tentative");
    for (const tr of pending) tr.hidden = true;
    lbl.onclick = () => {
      const hide = !pending[0].hidden;
      for (const tr of pending) tr.hidden = hide;
      lbl.textContent = hide ? "Xem thêm "+uncertain+" ID chưa tính" : "Ẩn ID chưa tính";
    };
    root.append(lbl);
  }
  wrapper.append(table);
  root.append(wrapper, element("small", "* Góc ước tính từ thời gian và vị trí hộp, chưa có số đo từ encoder.", "muted"));
}

// Mở lại kết quả video cục bộ mà không suy luận lại hoặc gửi thêm tệp.
async function openSavedVideo() {
  const job = new URLSearchParams(location.search).get("video");
  if (!job || !/^[A-Za-z0-9_-]+$/.test(job)) return;
  const base = "/media/" + job + "/";
  try {
    const response = await fetch(base+"report.json");
    if (!response.ok) throw Error();
    const report = await response.json();
    if (currentFiles.length || busy) return;
    if (report.input_mode !== "video_360" || !report.tracking) throw Error();
    renderResults({report,media_type:"video",media_url:base+"annotated.mp4",
      strip_url:base+"debug_strip.jpg",json_url:base+"report.json"});
  } catch {
    if (!currentFiles.length) showError("Không mở được phiên video đã lưu.");
  }
}
openSavedVideo();
