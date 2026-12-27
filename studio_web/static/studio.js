/* Drama 3 Local Studio Web UI Controller (Pure Local Workstation, Zero Benchmarks Inside App) */
(function () {
  "use strict";

  const I18N = {
    zh: {
      skip_main: "跳到主工作区",
      brand_sub: "本地配音工作台",
      tab_studio: "配音工作台",
      tab_voices: "角色音色库",
      tab_hardware: "硬件与选档",
      state_idle: "引擎未加载",
      state_loading: "加载模型中...",
      state_ready: "引擎已就绪",
      state_generating: "合成配音中...",
      state_encoding: "编码参考音...",
      state_unloading: "卸载释显存...",
      state_error: "引擎异常",
      eyebrow_engine: "ENGINE SESSION · 单会话串行隔离",
      probing_gpu: "正在自动识别本机显卡与内存...",
      checking_cache: "检查缓存中",
      cache_ready: "冷库与 W8 缓存已就绪",
      cache_missing: "首次加载将自动校验/准备缓存",
      lbl_free_vram: "空闲显存",
      lbl_avail_ram: "可用内存",
      lbl_commit_headroom: "提交余量",
      lbl_rec_tier: "自动识别档位",
      lbl_target_tier: "运行档位",
      opt_tier_auto: "自动推荐（优先 FP8）",
      opt_tier_24: "24 GiB · FP8 · 原始权重精度",
      opt_tier_16: "16 GiB · FP8 · 原始权重精度",
      opt_tier_12: "12 GiB · FP8 · 注意系统提交余量",
      opt_tier_8: "8 GiB · 量化 W8（有损）",
      lbl_storage_mode: "内存策略",
      opt_mode_auto: "自动选择（推荐）",
      opt_mode_full: "full · 整帧图全驻留（64G）",
      opt_mode_a: "A · 只读冷库缓读（32G 推荐）",
      opt_mode_b2: "B2 · 无缓冲有界 LRU（低内存）",
      lbl_b2_budget: "B2 预算 (GiB)",
      btn_load_engine: "加载引擎",
      btn_unload_engine: "卸载释放显存",
      w8_banner_title: "8 GiB 档位使用有损量化方案 w8g128_all：",
      w8_banner_body: "路由专家保留 FP8，其余部分线性层使用分组 INT8 量化。部分短句可能拖尾并达到长度上限。请试听并检查每句的结束状态。",
      eyebrow_composer: "DIALOGUE COMPOSER",
      composer_title: "台词编排与配音",
      mode_single: "单句精调",
      mode_script: "多角色剧本",
      lbl_voice_role: "配音角色 / 参考音",
      lbl_seed: "随机种子（相同种子可复现）",
      btn_dice: "随机",
      lbl_dialogue_text: "输入台词内容",
      ph_single_text: "请输入要合成的台词文本...",
      btn_split_script: "长文按句拆成剧本 →",
      single_limit_hint: "提示：单句生成上限 192 帧（约 8.9 秒语音）。较长独白请点上方「长文按句拆成剧本 →」，同角色连续台词会自动复用 32 行前缀快照提速。",
      btn_add_line: "+ 添加一句台词",
      btn_paste_script: "从文本批量导入",
      btn_clear_script: "清空列表",
      lbl_paste_hint: "每行一句，支持「角色名：台词」格式自动匹配已有角色：",
      ph_paste_script: "角色A：第一句台词。\n角色A：第二句台词。",
      btn_apply_paste: "解析并填入列表",
      btn_cancel: "取消",
      lbl_save_dir: "音频保存目录（每批自动新建子文件夹）",
      btn_reset_dir: "恢复默认路径",
      btn_browse: "选择目录...",
      btn_save_dir: "应用",
      btn_open_folder: "打开文件夹",
      hint_load_first: "打开页面默认不占用显存。点上方「加载引擎」即可配音；关闭页面或终端后约 4 秒自动卸载并释放显存。",
      hint_ready: "引擎已就绪，输入台词即可串行合成；关闭本页面后将自动释放显存（刷新页面不会卸载）。",
      hint_busy: "正在执行当前任务，请稍候...",
      btn_generate: "开始合成配音",
      eyebrow_monitor: "AUDIO MONITOR · 44.1 kHz",
      player_empty_title: "等待合成结果",
      player_empty_sub: "合成完成后将在此处显示交互式音量包络波形、本次生成耗时与 WAV 下载。",
      btn_play: "播放",
      btn_pause: "暂停",
      btn_dl_wav: "下载 WAV",
      activity_running: "引擎运行中...",
      eyebrow_history: "STUDIO TAKES",
      history_title: "当前目录生成记录",
      btn_refresh: "刷新",
      history_empty: "当前保存目录下还没有生成记录。生成的文件会以 44.1 kHz WAV 与无损 NPY 保存到你指定的保存目录。",
      eyebrow_voices: "VOICE REFERENCE LIBRARY",
      voices_heading: "角色音色库与参考音导入",
      voices_lead: "上传一段 3–15 秒清晰干声并填写对应台词原文。系统会自动转为 44.1 kHz 单声道 WAV，并通过独立同卡 CUDA 子进程（save_reference）完成声学编码。",
      btn_open_voices_dir: "打开音色库目录",
      voice_import_title: "导入新角色参考音",
      voice_busy_msg: "当前引擎处于已加载状态。为避免双 Codec 显存冲突并严守同卡隔离规则，导入新参考音前需先卸载引擎。",
      btn_unload_now: "立即卸载引擎",
      lbl_voice_name: "角色名称",
      ph_voice_name: "例如：角色A / Heroine_A",
      lbl_voice_file: "参考音频文件（WAV / FLAC / OGG，建议 3–15 秒）",
      dropzone_prompt: "点击选择或拖入音频文件",
      dropzone_sub: "自动下混单声道并重采样至 44,100 Hz · 保存在本地音色库",
      lbl_voice_transcript: "参考音频的逐字原文（必须与说话内容一致）",
      ph_voice_transcript: "输入这段参考音频里角色实际说的话...",
      btn_import_voice: "编码并添加到音色库",
      voice_path_prefix: "角色编码目录：",
      voice_list_title: "已导入的本地角色",
      voice_list_sub: "导入新角色后，重新加载引擎即可启用该角色与 32 行前缀加速。",
      voices_empty: "尚未导入本地角色参考音。你也可以直接在「配音工作台」选择「无参考音（默认音色）」直接合成。",
      eyebrow_hw: "HARDWARE ADVISOR · STUDY.ENGINE_V2.PLAN",
      hw_heading: "本机硬件自动识别与档位试算",
      hw_lead: "通过 CUDA PCI 总线号 + Windows LUID 精确匹配 DXGI 与 NVML 显卡（兼容各类 NVIDIA 独立显卡与核显/独显混合笔记本），并结合实时可用内存与提交余量自动判定最稳妥档位。",
      btn_reprobe: "重新检测本机硬件",
      stat_gpu: "检测到的计算显卡 (CUDA 0)",
      stat_vram: "有效可用显存 (DXGI / 物理)",
      stat_ram: "可用物理内存 (RAM)",
      stat_commit: "系统提交余量 (Commit Headroom)",
      eyebrow_sim: "WHAT-IF CALCULATOR",
      sim_title: "其他配置机器试算器",
      sim_sub: "拖动滑块模拟任意显卡空闲显存、可用内存和提交余量，即时验证其他电脑上的引擎准入结果与等效 CLI 命令。",
      btn_use_live: "填入本机读数",
      lbl_sim_target: "固定目标档",
      opt_auto: "自动",
      sim_loading: "计算中...",
      footer_disclaimer: "原创部分适用 MITNC-1.0 · 上游模型与 Fish Speech 适用 Fish Audio Community License v1.0 · 仅在本机运行",
      footer_docs: "使用手册 ↗",
      btn_view_notice: "许可与来源声明 (NOTICE)",
      btn_close: "关闭",
      voice_none: "无参考音（Drama 3 默认音色）",
      badge_lossless: "FP8 · 原始权重精度",
      badge_w8: "量化 W8 (有损)",
      badge_loaded: "已载入会话",
      badge_not_loaded: "需重载生效",
      badge_recommended: "当前推荐",
      badge_fit: "本机可跑",
      badge_unfit: "余量不足",
      btn_use_tier: "切换到此档",
      btn_copy: "复制",
      btn_copied: "已复制",
      btn_delete: "删除",
      btn_zip: "打包 ZIP",
      btn_open_batch: "打开目录",
      kind_hit: "前缀命中 HIT",
      kind_build: "建缓存 BUILD",
      kind_stock: "无参考 STOCK",
      prefix_hint_tpl: "检测到 {roles} 个角色含多句连续台词：同角色首句自动构建 32 行前缀快照，后续 {hits} 句将直接命中恢复（约 0.5 ms），省去重复参考音预填充。",
    },
    en: {
      skip_main: "Skip to workspace",
      brand_sub: "Local Voice Studio",
      tab_studio: "Voice Studio",
      tab_voices: "Voice Library",
      tab_hardware: "Hardware & Plan",
      state_idle: "Engine Idle",
      state_loading: "Loading Model...",
      state_ready: "Engine Ready",
      state_generating: "Synthesizing...",
      state_encoding: "Encoding Voice...",
      state_unloading: "Unloading...",
      state_error: "Engine Error",
      eyebrow_engine: "ENGINE SESSION · SINGLE-OWNER SERIAL",
      probing_gpu: "Detecting local GPU & memory...",
      checking_cache: "Checking cache",
      cache_ready: "Cold FP8 & W8 caches ready",
      cache_missing: "First load will verify/prepare caches",
      lbl_free_vram: "Free VRAM",
      lbl_avail_ram: "Available RAM",
      lbl_commit_headroom: "Commit Headroom",
      lbl_rec_tier: "Detected Tier",
      lbl_target_tier: "VRAM Tier",
      opt_tier_auto: "Auto (prefer FP8)",
      opt_tier_24: "24 GiB · FP8 · original precision",
      opt_tier_16: "16 GiB · FP8 · original precision",
      opt_tier_12: "12 GiB · FP8 · check commit headroom",
      opt_tier_8: "8 GiB · Quantized W8 (Lossy)",
      lbl_storage_mode: "Memory Policy",
      opt_mode_auto: "Auto (Recommended)",
      opt_mode_full: "full · Frame Graph + All Pinned (64G)",
      opt_mode_a: "A · Read-Only Cold Store + OS Cache (32G)",
      opt_mode_b2: "B2 · Unbuffered + Bounded LRU (Low RAM)",
      lbl_b2_budget: "B2 Budget (GiB)",
      btn_load_engine: "Load Engine",
      btn_unload_engine: "Unload & Free VRAM",
      w8_banner_title: "8 GiB tier uses lossy quantization (w8g128_all): ",
      w8_banner_body: "Routed experts keep FP8. Selected non-expert layers use groupwise INT8. A short line can trail into silence and hit the length cap. Listen and check how each line ended.",
      eyebrow_composer: "DIALOGUE COMPOSER",
      composer_title: "Dialogue & Script Synthesis",
      mode_single: "Single Line",
      mode_script: "Galgame Script",
      lbl_voice_role: "Speaker / Reference Voice",
      lbl_seed: "Seed (Reproducible)",
      btn_dice: "Random",
      lbl_dialogue_text: "Dialogue Text",
      ph_single_text: "Enter dialogue text to synthesize...",
      btn_split_script: "Split into Script Batch →",
      single_limit_hint: "Tip: Drama 3 generates up to 192 frames (~8.9 s) per line. Split longer monologues into Script Batch so same-speaker lines automatically reuse 32-row prefix snapshots.",
      btn_add_line: "+ Add Line",
      btn_paste_script: "Import from Text",
      btn_clear_script: "Clear All",
      lbl_paste_hint: "One line per row. Supports 'Speaker: Dialogue' format to auto-match local voices:",
      ph_paste_script: "SpeakerA: First line.\nSpeakerA: Second line.",
      btn_apply_paste: "Parse into Queue",
      btn_cancel: "Cancel",
      lbl_save_dir: "Output Save Directory (auto-creates subfolder per batch)",
      btn_reset_dir: "Reset Default",
      btn_browse: "Browse...",
      btn_save_dir: "Apply",
      btn_open_folder: "Open Folder",
      hint_load_first: "Zero VRAM is used on startup. Click 'Load Engine' to start; closing this page automatically frees VRAM (~4 s grace for refresh).",
      hint_ready: "Engine is ready (serial single-session). Closing the last studio tab automatically unloads and frees VRAM.",
      hint_busy: "Engine is busy with the current task...",
      btn_generate: "Synthesize Voice",
      eyebrow_monitor: "AUDIO MONITOR · 44.1 kHz",
      player_empty_title: "Ready for Output",
      player_empty_sub: "Generated takes appear here with an interactive waveform, per-take duration, and 44.1 kHz WAV export.",
      btn_play: "Play",
      btn_pause: "Pause",
      btn_dl_wav: "Download WAV",
      activity_running: "Engine working...",
      eyebrow_history: "STUDIO TAKES",
      history_title: "Output History in Current Folder",
      btn_refresh: "Refresh",
      history_empty: "No takes found in the current save folder yet. Outputs are saved as 44.1 kHz WAV + float32 NPY in your chosen directory.",
      eyebrow_voices: "VOICE REFERENCE LIBRARY",
      voices_heading: "Reference Voices & CUDA Import",
      voices_lead: "Upload 3–15 s of clean speech with its exact transcript. Audio is normalized to mono 44.1 kHz WAV and encoded via the isolated same-GPU CUDA subprocess (save_reference).",
      btn_open_voices_dir: "Open Voices Folder",
      voice_import_title: "Import New Reference Voice",
      voice_busy_msg: "The synthesis engine is currently loaded. Unload the engine first so reference encoding runs cleanly in its own isolated CUDA process.",
      btn_unload_now: "Unload Engine Now",
      lbl_voice_name: "Voice Name",
      ph_voice_name: "e.g. SpeakerA / Heroine_A",
      lbl_voice_file: "Reference Audio (WAV / FLAC / OGG, 3–15 s recommended)",
      dropzone_prompt: "Click or drop an audio file here",
      dropzone_sub: "Auto mono downmix + 44,100 Hz resample · Stored locally in voice library",
      lbl_voice_transcript: "Exact Transcript of the Reference Audio",
      ph_voice_transcript: "Type the exact spoken words from this reference clip...",
      btn_import_voice: "Encode & Save Voice",
      voice_path_prefix: "Voice storage path: ",
      voice_list_title: "Local Voices",
      voice_list_sub: "After adding a new voice, reload the engine to activate it with 32-row prefix caching.",
      voices_empty: "No local reference voices imported yet. You can also test immediately using 'No Reference (Default Voice)' in Voice Studio.",
      eyebrow_hw: "HARDWARE ADVISOR · STUDY.ENGINE_V2.PLAN",
      hw_heading: "Auto Hardware Detection & Tier Simulator",
      hw_lead: "Matches the active CUDA GPU to DXGI & NVML by exact PCI Bus ID and Windows LUID (works on any NVIDIA GPU and Optimus hybrid laptops) and checks real-time free VRAM, RAM, and commit headroom.",
      btn_reprobe: "Re-probe Hardware",
      stat_gpu: "Detected Compute GPU (CUDA 0)",
      stat_vram: "Effective Free VRAM (DXGI / Physical)",
      stat_ram: "Available Physical RAM",
      stat_commit: "System Commit Headroom",
      eyebrow_sim: "WHAT-IF CALCULATOR",
      sim_title: "Hardware Tier Simulator",
      sim_sub: "Adjust available VRAM, RAM, and commit headroom to verify admission rules and CLI flags for any PC configuration.",
      btn_use_live: "Use Live Readings",
      lbl_sim_target: "Pin Target Tier",
      opt_auto: "Auto",
      sim_loading: "Calculating...",
      footer_disclaimer: "Original work under MITNC-1.0 · Model and Fish Speech under Fish Audio Community License v1.0 · Local use",
      footer_docs: "User Manual ↗",
      btn_view_notice: "License & Attribution (NOTICE)",
      btn_close: "Close",
      voice_none: "No Reference (Drama 3 Default)",
      badge_lossless: "FP8 · original precision",
      badge_w8: "Quantized W8 (Lossy)",
      badge_loaded: "Loaded in Session",
      badge_not_loaded: "Reload to Activate",
      badge_recommended: "Recommended",
      badge_fit: "Fits Hardware",
      badge_unfit: "Insufficient Headroom",
      btn_use_tier: "Select Tier",
      btn_copy: "Copy",
      btn_copied: "Copied",
      btn_delete: "Delete",
      btn_zip: "Export ZIP",
      btn_open_batch: "Open Folder",
      kind_hit: "Prefix HIT",
      kind_build: "Prefix BUILD",
      kind_stock: "Zero-Ref STOCK",
      prefix_hint_tpl: "{roles} speaker(s) appear across multiple lines: the first line builds a 32-row prefix snapshot and {hits} follow-up line(s) restore in ~0.5 ms without re-prefilling the reference audio.",
    },
  };

  const state = {
    lang: localStorage.getItem("drama3_studio_lang") || (navigator.language.toLowerCase().startsWith("en") ? "en" : "zh"),
    tab: "studio",
    composeMode: "single",
    health: null,
    settings: null,
    hardware: null,
    engine: null,
    voices: [],
    history: [],
    scriptLines: [
      { id: "line_001", role: "", seed: 1214, text: "" },
    ],
    player: {
      url: null,
      peaks: [],
      item: null,
      playing: false,
    },
    selectedFile: null,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function t(key) {
    return (I18N[state.lang] && I18N[state.lang][key]) || I18N.zh[key] || key;
  }

  function esc(str) {
    return String(str ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  }

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "00:00.0";
    const m = Math.floor(sec / 60);
    const s = sec - m * 60;
    return `${String(m).padStart(2, "0")}:${s < 10 ? "0" : ""}${s.toFixed(1)}`;
  }

  function toast(msg, kind = "info") {
    const stack = $("#toastStack");
    const el = document.createElement("div");
    el.className = `toast ${kind === "error" ? "is-error" : kind === "warn" ? "is-warn" : ""}`;
    el.textContent = msg;
    stack.appendChild(el);
    setTimeout(() => el.remove(), 4600);
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const text = await res.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch (_) {}
    if (!res.ok) {
      const detail = (data && (data.detail || data.error)) || text || `HTTP ${res.status}`;
      const err = new Error(detail);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  /* ---------------- i18n ---------------- */
  function applyI18n() {
    document.documentElement.lang = state.lang === "en" ? "en" : "zh-CN";
    $("#langToggle").textContent = state.lang === "en" ? "中文" : "EN";
    $$("[data-i18n]").forEach((el) => {
      const key = el.getAttribute("data-i18n");
      if (key) el.textContent = t(key);
    });
    $$("[data-i18n-placeholder]").forEach((el) => {
      const key = el.getAttribute("data-i18n-placeholder");
      if (key) el.setAttribute("placeholder", t(key));
    });
    updateFooterDocsLink();
    renderEngineStatus();
    renderVoiceSelects();
    renderScriptLines();
    renderVoicesList();
    renderHardwareView();
    renderHistory();
    updatePlayerPlayButton();
  }

  function updateFooterDocsLink() {
    if (!state.health) return;
    const docsUrl = state.lang === "en" && state.health.guide_docs_en
      ? state.health.guide_docs_en
      : state.health.guide_docs_zh;
    const link = $("#footerDocsLink");
    if (link) {
      link.hidden = !docsUrl;
      if (docsUrl) link.href = docsUrl;
    }
  }

  /* ---------------- Tabs ---------------- */
  function switchTab(tab) {
    state.tab = tab;
    $$(".nav-tab").forEach((btn) => {
      const active = btn.dataset.tab === tab;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    $$(".tab-panel").forEach((panel) => {
      const active = panel.id === `panel-${tab}`;
      panel.hidden = !active;
      panel.classList.toggle("is-active", active);
    });
    if (tab === "studio") drawWaveform();
    if (tab === "hardware") runSimulator();
  }

  /* ---------------- Settings (Custom Save Directory) ---------------- */
  async function loadSettings() {
    try {
      state.settings = await api("/api/settings");
      renderSettings();
    } catch (_) {}
  }

  function renderSettings() {
    if (!state.settings) return;
    $("#outputDirInput").value = state.settings.output_dir || "";
    $("#btnResetOutputDir").hidden = !state.settings.is_custom_output_dir;
    $("#voicesDirPath").textContent = state.settings.voices_dir || "--";
  }

  async function onApplyOutputDir() {
    const raw = $("#outputDirInput").value.trim();
    if (!raw) {
      toast(state.lang === "en" ? "Please enter a full folder path" : "请输入完整的保存文件夹路径", "warn");
      return;
    }
    try {
      const res = await api("/api/settings", { method: "PUT", body: JSON.stringify({ output_dir: raw }) });
      state.settings = res.settings;
      renderSettings();
      await loadHistory();
      toast(state.lang === "en" ? `Output folder saved: ${res.settings.output_dir}` : `已切换保存路径：${res.settings.output_dir}`);
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function onBrowseOutputDir() {
    $("#btnBrowseOutputDir").disabled = true;
    try {
      const res = await api("/api/settings/browse", { method: "POST" });
      if (!res.cancelled && res.settings) {
        state.settings = res.settings;
        renderSettings();
        await loadHistory();
        toast(state.lang === "en" ? `Output folder set: ${res.settings.output_dir}` : `已选择保存目录：${res.settings.output_dir}`);
      }
    } catch (err) {
      toast(err.message, "error");
    } finally {
      $("#btnBrowseOutputDir").disabled = false;
    }
  }

  async function onResetOutputDir() {
    if (!state.settings || !state.settings.default_output_dir) return;
    try {
      const res = await api("/api/settings", {
        method: "PUT",
        body: JSON.stringify({ output_dir: state.settings.default_output_dir }),
      });
      state.settings = res.settings;
      renderSettings();
      await loadHistory();
      toast(state.lang === "en" ? "Restored default output folder" : "已恢复默认保存目录");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function openFolderInExplorer(target = "outputs", batchId = null) {
    try {
      await api("/api/settings/open-folder", {
        method: "POST",
        body: JSON.stringify({ target, batch_id: batchId }),
      });
    } catch (err) {
      toast(err.message, "error");
    }
  }

  /* ---------------- Hardware & Simulator ---------------- */
  async function loadHardware(refresh = false) {
    try {
      const data = await api(`/api/hardware${refresh ? "?refresh=1" : ""}`);
      state.hardware = data;
      renderHardwareView();
      renderEngineStatus();
    } catch (err) {
      $("#studioGpuName").textContent = `Probe error: ${err.message}`;
    }
  }

  function renderHardwareView() {
    const hw = state.hardware;
    if (!hw) return;
    if (!hw.ok) {
      $("#studioGpuName").textContent = hw.error || "Hardware telemetry unavailable";
      return;
    }
    const g = hw.gib;
    const cudaReady = hw.cuda_ready !== false;

    if (cudaReady) {
      $("#studioGpuName").textContent = `${hw.gpu} (${g.physical_vram.toFixed(1)} GiB)`;
      $("#mFreeVram").textContent = `${g.vram_free_effective.toFixed(2)} GiB`;
    } else {
      $("#studioGpuName").textContent = state.lang === "en"
        ? `No NVIDIA CUDA GPU (${hw.gpu})`
        : `未检测到 NVIDIA CUDA 显卡（当前：${hw.gpu}）`;
      $("#mFreeVram").textContent = "N/A";
    }
    $("#mAvailRam").textContent = `${g.ram_available.toFixed(1)} GiB`;
    $("#mCommitHead").textContent = `${g.commit_headroom.toFixed(1)} GiB`;

    const autoRec = hw.recommended && hw.recommended.ok ? hw.recommended.plan : null;
    const explicitRec = hw.best_explicit || null;
    if (autoRec) {
      $("#mRecTier").textContent = `${autoRec.tier} GiB · ${autoRec.mode}`;
    } else if (explicitRec) {
      $("#mRecTier").textContent = state.lang === "en"
        ? `${explicitRec.tier} GiB (explicit)`
        : `${explicitRec.tier} GiB（需显式选档）`;
    } else {
      $("#mRecTier").textContent = cudaReady ? (state.lang === "en" ? "Insufficient" : "余量不足") : "N/A";
    }

    // Diagnostics banner on Studio tab (CUDA unavailable or tight headroom)
    const diag = $("#hwDiagBanner");
    if (!cudaReady) {
      diag.hidden = false;
      diag.innerHTML = `<span>${esc(state.lang === "en"
        ? `CUDA GPU unavailable (${hw.cuda_error || "No NVIDIA CUDA device"}). Inference requires a Windows NVIDIA CUDA GPU; you can still use the Hardware Simulator tab.`
        : `未检测到可用的 NVIDIA CUDA 显卡（${hw.cuda_error || "无受支持设备"}）。本地推理需要 NVIDIA CUDA 显卡，但你仍可在「硬件与选档」页试算其他电脑配置。`)}</span>`;
    } else if (hw.requires_explicit_target && explicitRec) {
      diag.hidden = false;
      diag.innerHTML = `
        <span>${esc(state.lang === "en"
          ? `Free VRAM (${g.vram_free_effective.toFixed(2)} GiB) is just below the automatic 1 GiB margin, but explicitly selecting ${explicitRec.tier} GiB passes resource guards.`
          : `当前空闲显存（${g.vram_free_effective.toFixed(2)} GiB）略低于自动模式预留的 1 GiB 保险余量，但手动指定 ${explicitRec.tier} GiB 仍可通过准入检查。`)}</span>
        <button type="button" class="btn btn-outline btn-sm" id="btnPickExplicitRec">${esc(state.lang === "en" ? `Select ${explicitRec.tier} GiB` : `改选 ${explicitRec.tier} GiB`)}</button>
      `;
      $("#btnPickExplicitRec").addEventListener("click", () => {
        $("#tierSelect").value = String(explicitRec.tier);
        updateW8Banner();
      });
    } else {
      diag.hidden = true;
    }

    // Hardware tab cards
    $("#hwCardGpu").textContent = hw.gpu;
    $("#hwCardDriver").textContent = cudaReady && hw.device
      ? `Driver ${hw.device.driver || "?"} · PCI ${hw.device.pci}`
      : (hw.cuda_error || "Non-CUDA display adapter");
    $("#hwCardVram").textContent = cudaReady ? `${g.vram_free_effective.toFixed(2)} GiB` : "N/A";
    $("#hwCardVramSub").textContent = cudaReady
      ? `DXGI ${g.local_used.toFixed(2)} / ${g.local_budget.toFixed(2)} GiB · Phys ${g.vram_free_physical.toFixed(2)} / ${g.physical_vram.toFixed(2)} GiB`
      : `Adapter VRAM ${g.physical_vram.toFixed(2)} GiB`;
    $("#hwCardRam").textContent = `${g.ram_available.toFixed(1)} GiB`;
    $("#hwCardRamSub").textContent = g.ram_total > 0
      ? (state.lang === "en" ? `Installed physical RAM ${g.ram_total.toFixed(1)} GiB` : `物理内存总量 ${g.ram_total.toFixed(1)} GiB（按实时可用量判定）`)
      : (state.lang === "en" ? "Live available bytes" : "实时可用字节，非插槽标称值");
    $("#hwCardCommit").textContent = `${g.commit_headroom.toFixed(1)} GiB`;
    $("#hwCardCommitSub").textContent = `Sys ${g.sys_commit.toFixed(1)} / ${g.sys_limit.toFixed(1)} GiB`;

    // Adapter inventory banner (helpful for hybrid iGPU+dGPU laptops & multi-GPU rigs; ignore Microsoft Basic Render 0x1414)
    const adBanner = $("#hwAdaptersBanner");
    const adapters = (hw.dxgi_adapters || []).filter((a) => String(a.vendor_id || "").toLowerCase() !== "0x1414");
    const cudaDevs = hw.cuda_devices || [];
    if (adapters.length > 1 || cudaDevs.length > 1 || !cudaReady) {
      const names = adapters.map((a) => `${a.name} (${(a.vram_bytes / (1024 ** 3)).toFixed(1)} GiB${a.is_nvidia ? ", NVIDIA" : ""})`).join(" · ");
      adBanner.hidden = false;
      adBanner.className = `banner ${cudaReady ? "banner-soft" : "banner-warn"}`;
      adBanner.textContent = state.lang === "en"
        ? `Detected display adapters (${adapters.length}) / CUDA GPUs (${cudaDevs.length}): ${names}. Engine automatically binds to CUDA device 0 by exact PCI Bus ID + LUID.`
        : `检测到 ${adapters.length} 个显示适配器 / ${cudaDevs.length} 张 CUDA 显卡：${names}。引擎按精确 PCI 总线号与 LUID 自动锁定 CUDA 0 号独显（兼容双显卡笔记本）。`;
    } else {
      adBanner.hidden = true;
    }

    const grid = $("#tierCardsGrid");
    grid.innerHTML = "";
    const tierOrder = [24, 16, 12, 8];
    const recTier = autoRec ? autoRec.tier : (explicitRec ? explicitRec.tier : null);
    for (const tier of tierOrder) {
      const avail = hw.tier_availability && hw.tier_availability[String(tier)];
      const ok = avail && avail.ok;
      const p = ok ? avail.plan : null;
      const isRec = ok && recTier === tier;
      const card = document.createElement("div");
      card.className = `tier-card ${ok ? "is-fit" : "is-unfit"} ${isRec ? "is-recommended" : ""}`;

      const badge = isRec
        ? `<span class="badge badge-dark">${esc(t("badge_recommended"))}</span>`
        : ok
          ? `<span class="badge badge-lossless">${esc(t("badge_fit"))}</span>`
          : `<span class="badge badge-neutral">${esc(t("badge_unfit"))}</span>`;

      const precBadge = tier === 8
        ? `<span class="badge badge-w8">${esc(t("badge_w8"))}</span>`
        : `<span class="badge badge-lossless">${esc(t("badge_lossless"))}</span>`;

      card.innerHTML = `
        <div class="tier-card-top"><h3>${tier} GiB</h3>${badge}</div>
        <div>${precBadge}</div>
        ${ok ? `
          <dl>
            <dt>${state.lang === "en" ? "Policy" : "运行模式"}</dt><dd class="mono">${esc(p.mode)} (${esc(p.graph)})</dd>
            <dt>${state.lang === "en" ? "GPU / Warm" : "显存 / 锁页行"}</dt><dd class="mono">${p.gpu_slots} / ${p.warm_slots}</dd>
            <dt>${state.lang === "en" ? "VRAM Guard" : "显存门槛"}</dt><dd class="mono">${p.vram_guard_gib.toFixed(2)} GiB</dd>
            <dt>${state.lang === "en" ? "Commit Guard" : "提交门槛"}</dt><dd class="mono">${p.commit_guard_gib.toFixed(2)} GiB</dd>
          </dl>
          <button type="button" class="btn btn-outline btn-sm" data-pick-tier="${tier}">${esc(t("btn_use_tier"))}</button>
        ` : `<p class="muted-small">${esc(avail ? avail.error : "Insufficient headroom")}</p>`}
      `;
      grid.appendChild(card);
    }
    grid.querySelectorAll("[data-pick-tier]").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#tierSelect").value = btn.getAttribute("data-pick-tier");
        updateW8Banner();
        switchTab("studio");
        toast(state.lang === "en" ? `Selected ${btn.getAttribute("data-pick-tier")} GiB tier` : `已切换至 ${btn.getAttribute("data-pick-tier")} GiB 档位`);
      });
    });
  }

  let simTimer = null;
  function scheduleSimulator() {
    clearTimeout(simTimer);
    simTimer = setTimeout(runSimulator, 90);
  }

  async function runSimulator() {
    const vram = Number($("#simVram").value);
    const ram = Number($("#simRam").value);
    const commit = Number($("#simCommit").value);
    const targetRaw = $("#simTarget").value;
    const mode = $("#simMode").value;
    $("#simVramVal").textContent = `${vram.toFixed(1)} GiB`;
    $("#simRamVal").textContent = `${ram} GiB`;
    $("#simCommitVal").textContent = `${commit} GiB`;

    const payload = {
      free_vram_gib: vram,
      available_ram_gib: ram,
      commit_headroom_gib: commit,
      target: targetRaw ? Number(targetRaw) : null,
      mode,
      cache_gib: mode === "B2" ? Math.min(12, Math.max(8, Math.floor(ram / 2))) : 0,
    };
    try {
      const res = await api("/api/plan", { method: "POST", body: JSON.stringify(payload) });
      const box = $("#simResultBox");
      if (!res.ok) {
        box.innerHTML = `
          <div class="banner banner-warn"><strong>${state.lang === "en" ? "Admission rejected" : "未通过资源准入"}</strong><span>${esc(res.error)}</span></div>
          <p class="muted-small">${state.lang === "en" ? "Increase free VRAM / RAM / commit headroom or select a lower VRAM tier." : "请调高空闲显存、可用内存或提交余量，或改选更低的显存档位。"}</p>
        `;
        return;
      }
      const p = res.plan;
      const precTag = p.lossless
        ? `<span class="badge badge-lossless">${esc(t("badge_lossless"))}</span>`
        : `<span class="badge badge-w8">${esc(t("badge_w8"))}</span>`;
      box.innerHTML = `
        <div class="tier-card-top">
          <h3>${p.tier} GiB · mode=${esc(p.mode)}</h3>
          ${precTag}
        </div>
        <div class="hw-metrics">
          <span class="metric-chip"><small>GPU Slots</small><strong class="mono">${p.gpu_slots} / ${p.total_slots}</strong></span>
          <span class="metric-chip"><small>Warm Slots</small><strong class="mono">${p.warm_slots}</strong></span>
          <span class="metric-chip"><small>Cold File</small><strong class="mono">${p.cold_slots}</strong></span>
          <span class="metric-chip"><small>Graph</small><strong class="mono">${esc(p.graph)}</strong></span>
        </div>
        <div class="hw-metrics">
          <span class="metric-chip"><small>VRAM Guard</small><strong class="mono">${p.vram_guard_gib.toFixed(2)} GiB</strong></span>
          <span class="metric-chip"><small>RAM Guard</small><strong class="mono">${p.ram_guard_gib.toFixed(2)} GiB</strong></span>
          <span class="metric-chip"><small>Commit Guard</small><strong class="mono">${p.commit_guard_gib.toFixed(2)} GiB</strong></span>
        </div>
        ${p.stop_note ? `<div class="banner banner-warn"><span>${esc(p.stop_note)}</span></div>` : ""}
        <div class="code-box">
          <code id="simCliCode">${esc(p.cli_command)}</code>
          <button type="button" class="code-copy-btn" id="btnCopyCli">${esc(t("btn_copy"))}</button>
        </div>
      `;
      $("#btnCopyCli").addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(p.cli_command);
          $("#btnCopyCli").textContent = t("btn_copied");
          setTimeout(() => { if ($("#btnCopyCli")) $("#btnCopyCli").textContent = t("btn_copy"); }, 1400);
        } catch (_) {
          toast("Clipboard unavailable", "warn");
        }
      });
    } catch (err) {
      $("#simResultBox").innerHTML = `<div class="banner banner-warn">${esc(err.message)}</div>`;
    }
  }

  /* ---------------- Engine State & SSE ---------------- */
  async function loadEngineStatus() {
    try {
      state.engine = await api("/api/engine/status");
      renderEngineStatus();
    } catch (_) {}
  }

  function updateW8Banner() {
    const tier = $("#tierSelect").value;
    const activeTier = state.engine && state.engine.plan ? state.engine.plan.tier : null;
    $("#w8NoticeBanner").hidden = !(tier === "8" || activeTier === 8);
    $("#b2BudgetWrap").hidden = $("#modeSelect").value !== "B2";
  }

  function renderEngineStatus() {
    const st = state.engine;
    if (!st) return;
    const pill = $("#enginePill");
    const pillText = $("#enginePillText");
    const stateMap = {
      idle: ["is-idle", t("state_idle")],
      loading: ["is-busy", t("state_loading")],
      ready: ["is-ready", st.plan ? `${t("state_ready")} · ${st.plan.tier}G ${st.plan.scheme === "w8g128_all" ? "W8" : "FP8"}` : t("state_ready")],
      generating: ["is-busy", t("state_generating")],
      encoding: ["is-busy", t("state_encoding")],
      unloading: ["is-busy", t("state_unloading")],
      error: ["is-error", t("state_error")],
    };
    const [cls, label] = stateMap[st.state] || ["is-idle", st.state];
    pill.className = `engine-pill ${cls}`;
    pillText.textContent = label;

    const cacheBadge = $("#studioCacheBadge");
    if (st.cache) {
      cacheBadge.className = `badge ${st.cache.ready ? "badge-lossless" : "badge-neutral"}`;
      cacheBadge.textContent = st.cache.ready ? t("cache_ready") : t("cache_missing");
    }

    const cudaBlocked = state.hardware && state.hardware.ok && state.hardware.cuda_ready === false;
    const isLoaded = st.state === "ready" || st.state === "generating";
    const isBusy = st.state === "loading" || st.state === "generating" || st.state === "encoding" || st.state === "unloading";

    $("#btnLoadEngine").hidden = isLoaded;
    $("#btnLoadEngine").disabled = isBusy || cudaBlocked;
    $("#btnUnloadEngine").hidden = !isLoaded;
    $("#btnUnloadEngine").disabled = isBusy;
    $("#tierSelect").disabled = isLoaded || isBusy || cudaBlocked;
    $("#modeSelect").disabled = isLoaded || isBusy || cudaBlocked;
    $("#b2BudgetInput").disabled = isLoaded || isBusy || cudaBlocked;

    $("#btnGenerate").disabled = st.state !== "ready";
    $("#composerStatusHint").textContent =
      st.state === "ready" ? t("hint_ready") : isBusy ? t("hint_busy") : t("hint_load_first");

    $("#voiceBusyBanner").hidden = !isLoaded;
    $("#btnImportVoice").disabled = isLoaded || isBusy || cudaBlocked;

    const banner = $("#sessionBanner");
    if (st.state === "idle") {
      banner.hidden = true;
    } else {
      banner.hidden = false;
      banner.classList.toggle("is-error", st.state === "error");
      $("#sessionPhaseTag").textContent = String(st.phase || st.state).toUpperCase();
      if (st.state === "error") {
        $("#sessionSummaryText").textContent = st.last_error || st.detail || "Unknown error";
        $("#sessionMetaText").textContent = "";
      } else if (st.plan) {
        const prec = st.plan.scheme === "w8g128_all" ? "W8 (w8g128_all)" : "FP8";
        $("#sessionSummaryText").textContent =
          `${st.plan.tier} GiB · mode=${st.plan.mode} · ${prec} · GPU ${st.plan.gpu_slots} / Warm ${st.plan.warm_slots}`;
        const tele = st.telemetry;
        const parts = [];
        if (st.ready_s) parts.push(`load ${st.ready_s}s`);
        if (tele && tele.local_gib != null) parts.push(`DXGI ${tele.local_gib.toFixed(2)} GiB`);
        if (tele && tele.commit_gib != null) parts.push(`commit ${tele.commit_gib.toFixed(2)} GiB`);
        parts.push(`voices ${st.loaded_roles ? st.loaded_roles.length : 0}`);
        $("#sessionMetaText").textContent = parts.join(" · ");
      } else {
        $("#sessionSummaryText").textContent = st.detail || st.phase;
        $("#sessionMetaText").textContent = "";
      }
    }

    const actCard = $("#activityCard");
    if (st.state === "loading" || st.state === "generating" || st.state === "encoding") {
      actCard.hidden = false;
      $("#activityTitle").textContent =
        st.state === "loading" ? t("state_loading") : st.state === "encoding" ? t("state_encoding") : t("state_generating");
      if (st.active_batch) {
        const done = st.active_batch.completed || 0;
        const tot = Math.max(1, st.active_batch.total || 1);
        $("#activityCounter").textContent = `${done} / ${tot}`;
        $("#activityBar").style.width = `${Math.max(10, Math.round((done / tot) * 100))}%`;
      } else {
        $("#activityCounter").textContent = st.phase || "";
        $("#activityBar").style.width = st.state === "loading" ? "55%" : "40%";
      }
      $("#activityDetail").textContent = st.detail || "";
    } else {
      actCard.hidden = true;
    }

    updateW8Banner();
  }

  const CLIENT_ID = (typeof crypto !== "undefined" && crypto.randomUUID)
    ? crypto.randomUUID()
    : `tab_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
  let eventSource = null;

  function notifyClientBye() {
    if (eventSource) {
      try { eventSource.close(); } catch (_) {}
      eventSource = null;
    }
    try {
      const payload = new Blob([JSON.stringify({ client_id: CLIENT_ID })], { type: "application/json" });
      navigator.sendBeacon("/api/engine/client-bye", payload);
    } catch (_) {}
  }

  function connectEvents() {
    if (eventSource) {
      try { eventSource.close(); } catch (_) {}
    }
    const es = new EventSource(`/api/events?client_id=${encodeURIComponent(CLIENT_ID)}`);
    eventSource = es;
    es.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.event === "snapshot" && msg.status) {
          state.engine = msg.status;
          renderEngineStatus();
        } else if (msg.event === "phase" || msg.event === "status") {
          loadEngineStatus();
        } else if (msg.event === "loaded") {
          state.engine = msg.status;
          renderEngineStatus();
          renderVoiceSelects();
          loadHardware(true);
        } else if (msg.event === "unloaded") {
          loadEngineStatus();
          loadHardware(true);
        } else if (msg.event === "item_start" || msg.event === "item_done") {
          loadEngineStatus();
          if (msg.event === "item_done" && msg.item && msg.item.ok) {
            selectTakeForPlayer(msg.item);
          }
        } else if (msg.event === "batch_done") {
          loadEngineStatus();
          loadHistory();
        } else if (msg.event === "voice_imported") {
          loadVoices();
          loadEngineStatus();
        } else if (msg.event === "settings_updated" && msg.settings) {
          state.settings = msg.settings;
          renderSettings();
          loadHistory();
        }
      } catch (_) {}
    };
    es.onerror = () => {
      es.close();
      if (eventSource === es) {
        eventSource = null;
        setTimeout(connectEvents, 3000);
      }
    };
  }

  async function onLoadEngine() {
    const targetVal = $("#tierSelect").value;
    const modeVal = $("#modeSelect").value;
    const b2Budget = Number($("#b2BudgetInput").value) || 10;
    const payload = {
      target: targetVal === "auto" ? null : Number(targetVal),
      mode: modeVal,
      cache_gib: modeVal === "B2" ? b2Budget : 0,
    };
    $("#btnLoadEngine").disabled = true;
    try {
      toast(state.lang === "en" ? "Loading Drama 3 engine session..." : "正在加载 Drama 3 混合推理会话，请稍候...");
      const res = await api("/api/engine/load", { method: "POST", body: JSON.stringify(payload) });
      state.engine = res.status;
      renderEngineStatus();
      renderVoiceSelects();
      loadHardware(true);
      toast(state.lang === "en" ? `Engine ready (${res.status.plan.tier} GiB)` : `引擎加载完成（${res.status.plan.tier} GiB · ${res.status.ready_s}s）`);
    } catch (err) {
      toast(err.message, "error");
      loadEngineStatus();
    }
  }

  async function onUnloadEngine() {
    try {
      const res = await api("/api/engine/unload", { method: "POST" });
      state.engine = res.status;
      renderEngineStatus();
      renderVoiceSelects();
      loadHardware(true);
      toast(state.lang === "en" ? "Engine unloaded and VRAM released" : "已卸载引擎并彻底释放显存");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  /* ---------------- Voices ---------------- */
  async function loadVoices() {
    try {
      const res = await api("/api/voices");
      state.voices = res.voices || [];
      if (res.voices_dir) $("#voicesDirPath").textContent = res.voices_dir;
      renderVoiceSelects();
      renderVoicesList();
      renderScriptLines();
    } catch (_) {}
  }

  function buildVoiceOptionsHtml(selectedVal) {
    const loadedSet = new Set((state.engine && state.engine.loaded_roles) || []);
    const isLoaded = state.engine && (state.engine.state === "ready" || state.engine.state === "generating");
    let html = `<option value="">${esc(t("voice_none"))}</option>`;
    for (const v of state.voices) {
      const tag = isLoaded
        ? (loadedSet.has(v.id) ? ` [${t("badge_loaded")}]` : ` [${t("badge_not_loaded")}]`)
        : ` (${v.duration_s}s)`;
      const sel = v.id === selectedVal ? " selected" : "";
      html += `<option value="${esc(v.id)}"${sel}>${esc(v.name)}${esc(tag)}</option>`;
    }
    return html;
  }

  function renderVoiceSelects() {
    const sel = $("#singleVoice");
    const prev = sel.value;
    sel.innerHTML = buildVoiceOptionsHtml(prev);
  }

  function renderVoicesList() {
    const box = $("#voicesList");
    if (!state.voices.length) {
      box.innerHTML = `<div class="empty-state">${esc(t("voices_empty"))}</div>`;
      return;
    }
    const loadedSet = new Set((state.engine && state.engine.loaded_roles) || []);
    box.innerHTML = "";
    for (const v of state.voices) {
      const card = document.createElement("div");
      card.className = "voice-card";
      const peaks = (v.peaks || []).slice(0, 48);
      const waveBars = peaks.map((p) => `<span style="height:${Math.max(12, Math.round(p * 100))}%"></span>`).join("");
      const statusBadge = loadedSet.has(v.id)
        ? `<span class="badge badge-lossless">${esc(t("badge_loaded"))}</span>`
        : `<span class="badge badge-neutral">${v.duration_s}s · ${v.frames} frames</span>`;
      card.innerHTML = `
        <div class="voice-card-head">
          <div class="voice-card-title">
            <strong>${esc(v.name)}</strong>
            ${statusBadge}
          </div>
          <div class="take-btns">
            <button type="button" class="btn btn-outline btn-sm" data-play-voice="${esc(v.id)}">${esc(t("btn_play"))}</button>
            <button type="button" class="btn btn-danger btn-sm" data-del-voice="${esc(v.id)}">${esc(t("btn_delete"))}</button>
          </div>
        </div>
        <div class="voice-mini-wave" aria-hidden="true">${waveBars}</div>
        <div class="voice-transcript">${esc(v.transcript)}</div>
      `;
      box.appendChild(card);
    }
    box.querySelectorAll("[data-play-voice]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const v = state.voices.find((x) => x.id === btn.dataset.playVoice);
        if (v) {
          selectTakeForPlayer({
            text: v.transcript,
            role_name: v.name,
            audio_url: v.audio_url,
            duration_s: v.duration_s,
            peaks: v.peaks,
            kind: "reference",
          });
          switchTab("studio");
          playAudio();
        }
      });
    });
    box.querySelectorAll("[data-del-voice]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const vid = btn.dataset.delVoice;
        try {
          await api(`/api/voices/${encodeURIComponent(vid)}`, { method: "DELETE" });
          toast(state.lang === "en" ? "Voice deleted" : "已删除该本地角色");
          loadVoices();
        } catch (err) {
          toast(err.message, "error");
        }
      });
    });
  }

  function fileToBase64(file) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const result = String(reader.result || "");
        const idx = result.indexOf(",");
        resolve(idx >= 0 ? result.slice(idx + 1) : result);
      };
      reader.onerror = () => reject(reader.error || new Error("Failed to read file"));
      reader.readAsDataURL(file);
    });
  }

  async function onImportVoice(evt) {
    evt.preventDefault();
    const name = $("#voiceNameInput").value.trim();
    const transcript = $("#voiceTranscriptInput").value.trim();
    const file = state.selectedFile || ($("#voiceFileInput").files && $("#voiceFileInput").files[0]);
    if (!name || !transcript || !file) {
      toast(state.lang === "en" ? "Please fill name, audio file, and exact transcript." : "请完整填写角色名、音频文件与对应台词原文。", "warn");
      return;
    }
    $("#btnImportVoice").disabled = true;
    try {
      toast(state.lang === "en" ? "Encoding reference audio on CUDA..." : "正在使用独立 CUDA 子进程编码参考音...");
      const audio_base64 = await fileToBase64(file);
      await api("/api/voices", {
        method: "POST",
        body: JSON.stringify({ name, transcript, filename: file.name, audio_base64 }),
      });
      $("#voiceImportForm").reset();
      state.selectedFile = null;
      $("#voiceFileLabel").textContent = t("dropzone_prompt");
      toast(state.lang === "en" ? `Voice '${name}' imported!` : `角色「${name}」编码并导入成功！`);
      loadVoices();
    } catch (err) {
      toast(err.message, "error");
    } finally {
      renderEngineStatus();
    }
  }

  /* ---------------- Composer (Single & Script) ---------------- */
  function setComposeMode(mode) {
    state.composeMode = mode;
    $$("[data-compose-mode]").forEach((b) => b.classList.toggle("is-active", b.dataset.composeMode === mode));
    $("#composeSingle").hidden = mode !== "single";
    $("#composeScript").hidden = mode !== "script";
    if (mode === "script") renderScriptLines();
  }

  function renderScriptLines() {
    const list = $("#scriptLinesList");
    list.innerHTML = "";
    state.scriptLines.forEach((line, idx) => {
      const row = document.createElement("div");
      row.className = "script-line-item";
      row.innerHTML = `
        <div class="script-line-top">
          <span class="line-num-pill">#${String(idx + 1).padStart(2, "0")}</span>
          <select data-line-role="${idx}">${buildVoiceOptionsHtml(line.role)}</select>
          <input type="number" min="0" max="2147483647" value="${esc(line.seed)}" data-line-seed="${idx}" class="mono" title="Seed">
          <button type="button" class="btn btn-outline btn-sm" data-line-del="${idx}" title="Remove">✕</button>
        </div>
        <textarea data-line-text="${idx}" maxlength="500" placeholder="${esc(t("ph_single_text"))}">${esc(line.text)}</textarea>
      `;
      list.appendChild(row);
    });

    list.querySelectorAll("[data-line-role]").forEach((el) => {
      el.addEventListener("change", () => {
        state.scriptLines[Number(el.dataset.lineRole)].role = el.value;
        updatePrefixAdvice();
      });
    });
    list.querySelectorAll("[data-line-seed]").forEach((el) => {
      el.addEventListener("input", () => {
        state.scriptLines[Number(el.dataset.lineSeed)].seed = Number(el.value) || 1214;
      });
    });
    list.querySelectorAll("[data-line-text]").forEach((el) => {
      el.addEventListener("input", () => {
        state.scriptLines[Number(el.dataset.lineText)].text = el.value;
      });
    });
    list.querySelectorAll("[data-line-del]").forEach((el) => {
      el.addEventListener("click", () => {
        const idx = Number(el.dataset.lineDel);
        if (state.scriptLines.length > 1) {
          state.scriptLines.splice(idx, 1);
          renderScriptLines();
        }
      });
    });
    updatePrefixAdvice();
  }

  function updatePrefixAdvice() {
    const counts = {};
    for (const line of state.scriptLines) {
      if (line.role) counts[line.role] = (counts[line.role] || 0) + 1;
    }
    let multiRoles = 0;
    let hits = 0;
    for (const c of Object.values(counts)) {
      if (c >= 2) {
        multiRoles += 1;
        hits += c - 1;
      }
    }
    const box = $("#prefixAdvice");
    if (hits > 0) {
      box.hidden = false;
      box.textContent = t("prefix_hint_tpl").replace("{roles}", String(multiRoles)).replace("{hits}", String(hits));
    } else {
      box.hidden = true;
    }
  }

  function splitSingleToScript() {
    const raw = $("#singleText").value.trim();
    if (!raw) {
      toast(state.lang === "en" ? "Enter some text first" : "请先在输入框填写一段台词", "warn");
      return;
    }
    const parts = raw.split(/(?<=[。！？!?…\n])/).map((s) => s.trim()).filter(Boolean);
    const role = $("#singleVoice").value;
    const baseSeed = Number($("#singleSeed").value) || 1214;
    state.scriptLines = parts.map((text, idx) => ({
      id: `line_${String(idx + 1).padStart(3, "0")}`,
      role,
      seed: baseSeed + idx,
      text,
    }));
    setComposeMode("script");
  }

  function applyPastedScript() {
    const raw = $("#scriptPasteText").value.trim();
    if (!raw) return;
    const byName = new Map(state.voices.map((v) => [v.name.toLowerCase(), v.id]));
    const lines = raw.split(/\r?\n/).map((s) => s.trim()).filter(Boolean);
    const parsed = [];
    lines.forEach((line, idx) => {
      const m = line.match(/^([^：:]{1,24})[：:]\s*(.+)$/);
      let role = "";
      let text = line;
      if (m) {
        const hit = byName.get(m[1].trim().toLowerCase());
        if (hit) {
          role = hit;
          text = m[2].trim();
        }
      }
      parsed.push({ id: `line_${String(idx + 1).padStart(3, "0")}`, role, seed: 1214 + idx, text });
    });
    if (parsed.length) {
      state.scriptLines = parsed;
      $("#scriptPasteBox").hidden = true;
      $("#scriptPasteText").value = "";
      renderScriptLines();
    }
  }

  async function onGenerate() {
    let items;
    if (state.composeMode === "single") {
      const text = $("#singleText").value.trim();
      if (!text) {
        toast(state.lang === "en" ? "Please enter dialogue text" : "请先输入台词内容", "warn");
        return;
      }
      items = [{
        id: "line_001",
        text,
        role: $("#singleVoice").value || null,
        seed: Number($("#singleSeed").value) || 1214,
      }];
    } else {
      items = state.scriptLines
        .map((l, i) => ({ id: `line_${String(i + 1).padStart(3, "0")}`, text: l.text.trim(), role: l.role || null, seed: Number(l.seed) || 1214 }))
        .filter((l) => l.text.length > 0);
      if (!items.length) {
        toast(state.lang === "en" ? "Add at least one non-empty line" : "请至少填写一句非空台词", "warn");
        return;
      }
    }

    $("#btnGenerate").disabled = true;
    try {
      const res = await api("/api/generate", { method: "POST", body: JSON.stringify({ items }) });
      const batch = res.batch;
      const firstOk = (batch.items || []).find((x) => x.ok);
      if (firstOk) selectTakeForPlayer(firstOk);
      await loadHistory();
      toast(
        state.lang === "en"
          ? `Saved ${batch.succeeded}/${batch.total_items} lines to ${batch.saved_dir || state.settings?.output_dir || ""}`
          : `合成完成（${batch.succeeded}/${batch.total_items} 句），已保存至 ${batch.saved_dir || state.settings?.output_dir || ""}`
      );
    } catch (err) {
      toast(err.message, "error");
    } finally {
      loadEngineStatus();
    }
  }

  /* ---------------- Waveform Player & History ---------------- */
  function selectTakeForPlayer(item) {
    state.player.item = item;
    state.player.url = item.audio_url;
    state.player.peaks = item.peaks && item.peaks.length ? item.peaks : Array(64).fill(0.2);

    const audio = $("#audioEl");
    audio.src = item.audio_url;
    audio.load();

    $("#playerTitle").textContent = item.role_name ? `${item.role_name} · ${item.id || "Audio"}` : (item.id || "Drama 3 Take");
    $("#playerSubtitle").textContent = item.text || "";
    $("#playerTotTime").textContent = fmtTime(item.duration_s || 0);
    $("#playerCurTime").textContent = "00:00.0";

    const badges = $("#playerBadges");
    const chips = [];
    if (item.request_s != null) chips.push(`<span class="badge badge-dark mono">${item.request_s}s · RTF ${item.rtf ?? "--"}</span>`);
    if (item.kind === "hit") chips.push(`<span class="badge badge-lossless">${esc(t("kind_hit"))}</span>`);
    else if (item.kind === "build") chips.push(`<span class="badge badge-neutral">${esc(t("kind_build"))}</span>`);
    else if (item.kind === "stock") chips.push(`<span class="badge badge-neutral">${esc(t("kind_stock"))}</span>`);
    if (item.finish === "length") chips.push(`<span class="badge badge-w8">LENGTH CAP</span>`);
    badges.innerHTML = chips.join("");

    $("#btnPlayPause").disabled = false;
    const dl = $("#btnDownloadWav");
    dl.href = item.audio_url;
    dl.classList.remove("is-disabled");
    drawWaveform();
    renderHistory();
  }

  function updatePlayerPlayButton() {
    $("#btnPlayPause").textContent = state.player.playing ? t("btn_pause") : t("btn_play");
  }

  function playAudio() {
    const audio = $("#audioEl");
    if (!audio.src) return;
    audio.play().catch(() => {});
  }

  function drawWaveform() {
    const canvas = $("#waveCanvas");
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const w = Math.max(240, Math.round((rect.width || 560) * dpr));
    const h = Math.round(108 * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);

    const peaks = state.player.peaks.length ? state.player.peaks : Array(64).fill(0.14);
    const audio = $("#audioEl");
    const progress = audio.duration > 0 ? Math.min(1, Math.max(0, audio.currentTime / audio.duration)) : 0;

    const n = peaks.length;
    const gap = Math.max(2 * dpr, w / (n * 3.4));
    const barW = Math.max(2 * dpr, (w - gap * (n - 1)) / n);
    const midY = h / 2;

    for (let i = 0; i < n; i++) {
      const frac = i / n;
      const amp = Math.max(0.08, peaks[i]);
      const barH = amp * (h * 0.84);
      const x = i * (barW + gap);
      const y = midY - barH / 2;
      ctx.fillStyle = state.player.url
        ? (frac <= progress ? "#00694f" : "#bfd5ca")
        : "#dce5df";
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(x, y, barW, barH, 3 * dpr) : ctx.fillRect(x, y, barW, barH);
      ctx.fill();
    }

    if (state.player.url && progress > 0) {
      const px = progress * w;
      ctx.fillStyle = "#113c33";
      ctx.fillRect(px - dpr, 0, 2 * dpr, h);
    }
  }

  async function loadHistory() {
    try {
      const res = await api("/api/history");
      state.history = res.batches || [];
      renderHistory();
    } catch (_) {}
  }

  function renderHistory() {
    const box = $("#historyList");
    if (!state.history.length) {
      box.innerHTML = `<div class="empty-state">${esc(t("history_empty"))}</div>`;
      return;
    }
    box.innerHTML = "";
    for (const batch of state.history) {
      const card = document.createElement("div");
      card.className = "history-batch";
      const tierTag = batch.plan ? `${batch.plan.tier}G ${batch.plan.scheme === "w8g128_all" ? "W8" : "FP8"}` : "";
      const itemsHtml = (batch.items || []).map((item) => {
        if (!item.ok) {
          return `<div class="take-row"><div class="take-info"><div class="take-text">${esc(item.text)}</div><div class="take-sub" style="color:var(--danger)">${esc(item.error)}</div></div></div>`;
        }
        const active = state.player.url === item.audio_url ? " is-playing" : "";
        return `
          <div class="take-row${active}">
            <div class="take-info">
              <div class="take-text">${item.role_name ? `[${esc(item.role_name)}] ` : ""}${esc(item.text)}</div>
              <div class="take-sub mono">
                <span>${item.duration_s}s</span>
                <span>wait ${item.request_s}s</span>
                <span>RTF ${item.rtf ?? "--"}</span>
                <span>${esc(item.kind)}</span>
              </div>
            </div>
            <div class="take-btns">
              <button type="button" class="btn btn-primary btn-sm" data-play-take="${esc(batch.batch_id)}|${esc(item.id)}">${esc(t("btn_play"))}</button>
              <a class="btn btn-outline btn-sm" href="${esc(item.audio_url)}" download>WAV</a>
            </div>
          </div>
        `;
      }).join("");

      card.innerHTML = `
        <div class="batch-head">
          <div class="batch-meta mono">
            <span class="badge badge-neutral">${esc(tierTag)}</span>
            <span>${batch.succeeded}/${batch.total_items}</span>
            <span>${batch.total_audio_s}s audio</span>
          </div>
          <div class="batch-actions">
            <button type="button" class="btn btn-outline btn-sm" data-open-batch="${esc(batch.batch_id)}">${esc(t("btn_open_batch"))}</button>
            <a class="btn btn-outline btn-sm" href="${esc(batch.zip_url)}" download>${esc(t("btn_zip"))}</a>
            <button type="button" class="btn btn-danger btn-sm" data-del-batch="${esc(batch.batch_id)}">${esc(t("btn_delete"))}</button>
          </div>
        </div>
        <div class="batch-items">${itemsHtml}</div>
      `;
      box.appendChild(card);
    }

    box.querySelectorAll("[data-open-batch]").forEach((btn) => {
      btn.addEventListener("click", () => openFolderInExplorer("outputs", btn.dataset.openBatch));
    });
    box.querySelectorAll("[data-play-take]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const [bid, iid] = btn.dataset.playTake.split("|");
        const b = state.history.find((x) => x.batch_id === bid);
        const item = b && (b.items || []).find((x) => x.id === iid);
        if (item) {
          selectTakeForPlayer(item);
          playAudio();
        }
      });
    });
    box.querySelectorAll("[data-del-batch]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await api(`/api/history/${encodeURIComponent(btn.dataset.delBatch)}`, { method: "DELETE" });
          loadHistory();
        } catch (err) {
          toast(err.message, "error");
        }
      });
    });
  }

  /* ---------------- Bootstrap ---------------- */
  async function init() {
    $$(".nav-tab").forEach((btn) => btn.addEventListener("click", () => switchTab(btn.dataset.tab)));
    $$("[data-tab-jump]").forEach((el) => el.addEventListener("click", (e) => { e.preventDefault(); switchTab(el.dataset.tabJump); }));
    $("#langToggle").addEventListener("click", () => {
      state.lang = state.lang === "en" ? "zh" : "en";
      localStorage.setItem("drama3_studio_lang", state.lang);
      applyI18n();
    });

    $("#enginePill").addEventListener("click", () => switchTab("studio"));
    $("#tierSelect").addEventListener("change", updateW8Banner);
    $("#modeSelect").addEventListener("change", updateW8Banner);
    $("#btnRefreshHw").addEventListener("click", () => loadHardware(true));
    $("#btnProbeHardware").addEventListener("click", () => loadHardware(true));
    $("#btnLoadEngine").addEventListener("click", onLoadEngine);
    $("#btnUnloadEngine").addEventListener("click", onUnloadEngine);
    $("#btnUnloadForVoice").addEventListener("click", onUnloadEngine);

    // Output directory controls
    $("#btnBrowseOutputDir").addEventListener("click", onBrowseOutputDir);
    $("#btnApplyOutputDir").addEventListener("click", onApplyOutputDir);
    $("#btnResetOutputDir").addEventListener("click", onResetOutputDir);
    $("#btnOpenOutputDir").addEventListener("click", () => openFolderInExplorer("outputs", null));
    $("#btnOpenVoicesDir").addEventListener("click", () => openFolderInExplorer("voices", null));
    $("#outputDirInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        onApplyOutputDir();
      }
    });

    $$("[data-compose-mode]").forEach((b) => b.addEventListener("click", () => setComposeMode(b.dataset.composeMode)));
    $("#btnRandSeed").addEventListener("click", () => { $("#singleSeed").value = String(Math.floor(Math.random() * 900000) + 1000); });
    $("#singleText").addEventListener("input", () => { $("#singleCharCount").textContent = String($("#singleText").value.length); });
    $("#btnSplitToScript").addEventListener("click", splitSingleToScript);
    $("#btnAddScriptLine").addEventListener("click", () => {
      const idx = state.scriptLines.length;
      state.scriptLines.push({ id: `line_${String(idx + 1).padStart(3, "0")}`, role: "", seed: 1214 + idx, text: "" });
      renderScriptLines();
    });
    $("#btnTogglePasteScript").addEventListener("click", () => { $("#scriptPasteBox").hidden = !$("#scriptPasteBox").hidden; });
    $("#btnCancelPaste").addEventListener("click", () => { $("#scriptPasteBox").hidden = true; });
    $("#btnApplyPaste").addEventListener("click", applyPastedScript);
    $("#btnClearScript").addEventListener("click", () => {
      state.scriptLines = [{ id: "line_001", role: "", seed: 1214, text: "" }];
      renderScriptLines();
    });
    $("#btnGenerate").addEventListener("click", onGenerate);

    // Audio player bindings
    const audio = $("#audioEl");
    $("#btnPlayPause").addEventListener("click", () => {
      if (audio.paused) playAudio();
      else audio.pause();
    });
    audio.addEventListener("play", () => { state.player.playing = true; updatePlayerPlayButton(); });
    audio.addEventListener("pause", () => { state.player.playing = false; updatePlayerPlayButton(); });
    audio.addEventListener("ended", () => { state.player.playing = false; updatePlayerPlayButton(); drawWaveform(); });
    audio.addEventListener("timeupdate", () => {
      $("#playerCurTime").textContent = fmtTime(audio.currentTime);
      drawWaveform();
    });
    audio.addEventListener("loadedmetadata", () => {
      $("#playerTotTime").textContent = fmtTime(audio.duration);
      drawWaveform();
    });
    $("#waveCanvas").addEventListener("click", (e) => {
      if (!audio.duration) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const ratio = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
      audio.currentTime = ratio * audio.duration;
      drawWaveform();
    });
    $$(".rate-btn").forEach((btn) => btn.addEventListener("click", () => {
      $$(".rate-btn").forEach((b) => b.classList.remove("is-active"));
      btn.classList.add("is-active");
      audio.playbackRate = Number(btn.dataset.rate) || 1;
    }));
    window.addEventListener("resize", drawWaveform);

    // Voice import drag/drop
    const dz = $("#voiceDropzone");
    const fi = $("#voiceFileInput");
    fi.addEventListener("change", () => {
      const f = fi.files && fi.files[0];
      state.selectedFile = f || null;
      $("#voiceFileLabel").textContent = f ? `${f.name} (${(f.size / 1024).toFixed(0)} KiB)` : t("dropzone_prompt");
    });
    dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("is-dragover"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("is-dragover"));
    dz.addEventListener("drop", (e) => {
      e.preventDefault();
      dz.classList.remove("is-dragover");
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) {
        state.selectedFile = f;
        $("#voiceFileLabel").textContent = `${f.name} (${(f.size / 1024).toFixed(0)} KiB)`;
      }
    });
    $("#voiceImportForm").addEventListener("submit", onImportVoice);
    $("#btnRefreshVoices").addEventListener("click", loadVoices);
    $("#btnRefreshHistory").addEventListener("click", loadHistory);

    // Simulator controls
    ["#simVram", "#simRam", "#simCommit", "#simTarget", "#simMode"].forEach((sel) => {
      $(sel).addEventListener("input", scheduleSimulator);
      $(sel).addEventListener("change", scheduleSimulator);
    });
    $$("[data-sim-preset]").forEach((btn) => btn.addEventListener("click", () => {
      const [v, r, c] = btn.dataset.simPreset.split(",").map(Number);
      $("#simVram").value = String(v);
      $("#simRam").value = String(r);
      $("#simCommit").value = String(c);
      $("#simTarget").value = "";
      $("#simMode").value = "auto";
      runSimulator();
    }));
    $("#btnSimUseLive").addEventListener("click", () => {
      if (!state.hardware || !state.hardware.ok) return;
      const g = state.hardware.gib;
      $("#simVram").value = String(Math.max(4, Math.min(48, Math.floor(g.vram_free_effective * 2) / 2)));
      $("#simRam").value = String(Math.max(8, Math.min(192, Math.floor(g.ram_available))));
      $("#simCommit").value = String(Math.max(8, Math.min(256, Math.floor(g.commit_headroom))));
      $("#simTarget").value = "";
      $("#simMode").value = "auto";
      runSimulator();
    });

    // NOTICE dialog
    $("#btnShowNotice").addEventListener("click", async () => {
      try {
        const res = await api("/api/notice");
        $("#noticeContent").textContent = res.text;
        $("#noticeDialog").showModal();
      } catch (err) {
        toast(err.message, "error");
      }
    });
    $("#btnCloseNotice").addEventListener("click", () => $("#noticeDialog").close());

    applyI18n();
    drawWaveform();

    const params = new URLSearchParams(window.location.search);
    const qLang = params.get("lang");
    if (qLang === "zh" || qLang === "en") {
      state.lang = qLang;
      applyI18n();
    }
    const qTab = params.get("tab");
    if (qTab && ["studio", "voices", "hardware"].includes(qTab)) {
      switchTab(qTab);
    }

    try {
      state.health = await api("/api/health");
      if (state.health.settings) {
        state.settings = state.health.settings;
        renderSettings();
      }
      updateFooterDocsLink();
    } catch (_) {}

    await Promise.all([loadEngineStatus(), loadSettings(), loadHardware(false), loadVoices(), loadHistory()]);
    if (state.tab === "hardware") await runSimulator();
    if (params.get("nosse") !== "1") {
      connectEvents();
      window.addEventListener("pagehide", notifyClientBye);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
