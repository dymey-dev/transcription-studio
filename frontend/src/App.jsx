import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowUp,
  AudioLines,
  Cpu,
  Download,
  FileAudio,
  Folder,
  FolderOpen,
  HardDrive,
  LayoutDashboard,
  Menu,
  Mic,
  Moon,
  Music,
  Pause,
  Play,
  PlusCircle,
  RefreshCw,
  ScanText,
  Search,
  ShieldCheck,
  Sparkles,
  Sun,
  Trash2,
  Upload,
  Zap,
} from "lucide-react";
import {
  DEMUCS_MODELS,
  MODEL_OPTIONS,
  OCR_LANGUAGES,
  OCR_PROFILES,
  TRANSLATIONS,
  WHISPER_LANGUAGES,
} from "./i18n.js";

const CHUNK_UPLOAD_BYTES = 4 * 1024 * 1024;
const PAGE_SIZE = 100;
const JOBS_PAGE_SIZE = 15;
const ISOLATED_PAGE_SIZE = 10;

function formatClock(sec) {
  if (sec == null || Number.isNaN(sec)) return "00:00:00";
  const total = Math.max(0, Math.floor(sec));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return [h, m, s].map((v) => String(v).padStart(2, "0")).join(":");
}

function formatMsClock(sec) {
  if (sec == null || Number.isNaN(sec)) return "00:00:00.00";
  const msTotal = Math.max(0, Math.round(sec * 1000));
  const h = Math.floor(msTotal / 3600000);
  const m = Math.floor((msTotal % 3600000) / 60000);
  const s = Math.floor((msTotal % 60000) / 1000);
  const cs = Math.floor((msTotal % 1000) / 10);
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}.${String(cs).padStart(2, "0")}`;
}

function StatusBadge({ status, stage, t }) {
  const cls =
    status === "completed"
      ? "badge-success"
      : status === "error"
      ? "badge-error"
      : status === "paused"
      ? "badge-warning"
      : "badge-info";
  return (
    <span className={`badge badge-sm badge-soft ${cls}`}>
      {t[`stage_${stage}`] || stage}
    </span>
  );
}

export default function App() {
  const [langUI, setLangUI] = useState("km");
  const [theme, setTheme] = useState("dark");
  const t = TRANSLATIONS[langUI];

  // Admin navigation view: "overview" | "create" | "studio" | "isolator"
  const [navView, setNavView] = useState("overview");

  const [systemInfo, setSystemInfo] = useState(null);
  const [stats, setStats] = useState(null);
  const [jobs, setJobs] = useState([]);
  const [activeJobId, setActiveJobId] = useState(null);
  const [activeJob, setActiveJob] = useState(null);
  const [segments, setSegments] = useState([]);

  // Job creation & Demucs form state
  const [inputTab, setInputTab] = useState("local");
  const [selectedFile, setSelectedFile] = useState(null);
  const [localPath, setLocalPath] = useState("");
  const [folderMode, setFolderMode] = useState("merge");
  const [preset, setPreset] = useState("auto");
  const [modelSize, setModelSize] = useState("small");
  const [spokenLang, setSpokenLang] = useState("auto");
  const [strictZeroDrop, setStrictZeroDrop] = useState(true);
  const [useBatched, setUseBatched] = useState(false);
  const [beamSize, setBeamSize] = useState(2);
  const [batchSize, setBatchSize] = useState(4);
  const [isolateBgm, setIsolateBgm] = useState(false);
  const [demucsModel, setDemucsModel] = useState("htdemucs");
  const [detectGender, setDetectGender] = useState(true);

  // PaddleOCR state
  const [ocrProfile, setOcrProfile] = useState("balanced");
  const [ocrLang, setOcrLang] = useState("ch");
  const [ocrFps, setOcrFps] = useState(2.0);
  const [ocrConf, setOcrConf] = useState(0.55);
  const [ocrRoi, setOcrRoi] = useState({ x1: 0.05, x2: 0.95, y1: 0.70, y2: 0.95 });
  const [ocrPreviewSec, setOcrPreviewSec] = useState(15);
  const [ocrPreviewUrl, setOcrPreviewUrl] = useState("");
  const [ocrPreviewLoading, setOcrPreviewLoading] = useState(false);

  const [isSubmitting, setIsSubmitting] = useState(false);
  const [uploadPct, setUploadPct] = useState(0);
  const [errorBanner, setErrorBanner] = useState("");

  // Filesystem browser modal
  const browseModalRef = useRef(null);
  const [browseData, setBrowseData] = useState({ current: "", parent: "", dirs: [], files: [] });
  const [browseLoading, setBrowseLoading] = useState(false);

  // Studio playback & transcript controls
  const mediaRef = useRef(null);
  const [stemSource, setStemSource] = useState("original"); // "original" | "vocals" | "bgm"
  const [currentTime, setCurrentTime] = useState(0);
  const [searchQuery, setSearchQuery] = useState("");
  const [autoFollow, setAutoFollow] = useState(true);
  const [showWordChips, setShowWordChips] = useState(true);
  const [page, setPage] = useState(0);
  const [jobsPage, setJobsPage] = useState(0);
  const [isolatedPage, setIsolatedPage] = useState(0);
  const [editingSegId, setEditingSegId] = useState(null);
  const [editingText, setEditingText] = useState("");
  const activeSegRowRef = useRef(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    document.documentElement.setAttribute("lang", langUI);
  }, [langUI]);

  const refreshDashboard = useCallback(async () => {
    try {
      const [sysRes, jobsRes, statsRes] = await Promise.all([
        fetch("/api/system"),
        fetch("/api/jobs"),
        fetch("/api/stats"),
      ]);
      if (sysRes.ok) {
        const sysData = await sysRes.json();
        setSystemInfo(sysData);
        const recTier = sysData.hardware?.recommended_tier || "balanced";
        const recPreset = sysData.presets?.[recTier];
        if (recPreset) {
          setModelSize(recPreset.model_size);
          setUseBatched(Boolean(recPreset.use_batched));
          setBeamSize(recPreset.beam_size);
          setBatchSize(recPreset.batch_size);
        }
      }
      if (jobsRes.ok) {
        const list = await jobsRes.json();
        setJobs(list);
        if (list.length > 0 && !activeJobId) {
          setActiveJobId(list[0].id);
        }
      }
      if (statsRes.ok) {
        setStats(await statsRes.json());
      }
    } catch (err) {
      setErrorBanner(String(err));
    }
  }, [activeJobId]);

  useEffect(() => {
    refreshDashboard();
  }, [refreshDashboard]);

  // Poll jobs + stats every 3s while any job is active/queued
  useEffect(() => {
    const hasActive = jobs.some((j) => ["queued", "extracting", "running"].includes(j.status));
    if (!hasActive) return;
    const id = setInterval(() => {
      fetch("/api/jobs").then((r) => r.json()).then(setJobs).catch(() => {});
      fetch("/api/stats").then((r) => r.json()).then(setStats).catch(() => {});
    }, 3000);
    return () => clearInterval(id);
  }, [jobs]);

  const handlePresetChange = (nextPreset) => {
    setPreset(nextPreset);
    if (!systemInfo?.presets) return;
    const tier =
      nextPreset === "auto"
        ? systemInfo.hardware?.recommended_tier || "balanced"
        : nextPreset;
    const p = systemInfo.presets[tier];
    if (p) {
      setModelSize(p.model_size);
      setUseBatched(Boolean(p.use_batched));
      setBeamSize(p.beam_size);
      setBatchSize(p.batch_size);
    }
  };

  const fetchJobDetail = useCallback(async (jobId) => {
    if (!jobId) return;
    const res = await fetch(`/api/jobs/${jobId}`);
    if (!res.ok) return;
    const data = await res.json();
    setActiveJob(data.job);
    setSegments(data.segments || []);
  }, []);

  useEffect(() => {
    if (!activeJobId) {
      setActiveJob(null);
      setSegments([]);
      return;
    }
    setPage(0);
    setStemSource("original");
    fetchJobDetail(activeJobId);

    const es = new EventSource(`/api/jobs/${activeJobId}/events`);
    es.addEventListener("snapshot", (ev) => {
      const jobData = JSON.parse(ev.data);
      setActiveJob(jobData);
      setJobs((prev) => prev.map((j) => (j.id === jobData.id ? jobData : j)));
    });
    es.addEventListener("status", (ev) => {
      const payload = JSON.parse(ev.data);
      setActiveJob((prev) => (prev ? { ...prev, ...payload } : prev));
    });
    es.addEventListener("segments", (ev) => {
      const payload = JSON.parse(ev.data);
      setActiveJob((prev) =>
        prev
          ? {
              ...prev,
              progress: payload.progress,
              processed_sec: payload.processed_sec,
              duration_sec: payload.duration_sec,
              speed_factor: payload.speed_factor,
              eta_sec: payload.eta_sec,
              completed_chunks: payload.completed_chunks,
              total_chunks: payload.total_chunks,
              detected_language: payload.detected_language || prev.detected_language,
            }
          : prev
      );
      if (Array.isArray(payload.segments) && payload.segments.length > 0) {
        setSegments((prev) => [...prev, ...payload.segments]);
      }
    });
    es.addEventListener("paused", () => {
      fetchJobDetail(activeJobId);
      fetch("/api/jobs").then((r) => r.json()).then(setJobs).catch(() => {});
    });
    es.addEventListener("completed", () => {
      fetchJobDetail(activeJobId);
      fetch("/api/jobs").then((r) => r.json()).then(setJobs).catch(() => {});
      fetch("/api/stats").then((r) => r.json()).then(setStats).catch(() => {});
      es.close();
    });
    es.addEventListener("error", (ev) => {
      if (ev.data) {
        try {
          const payload = JSON.parse(ev.data);
          if (payload.error) setErrorBanner(payload.error);
        } catch {
          // ignore
        }
      }
      fetchJobDetail(activeJobId);
    });

    return () => {
      es.close();
    };
  }, [activeJobId, fetchJobDetail]);

  const openBrowseModal = async (startPath = "") => {
    browseModalRef.current?.showModal();
    await loadBrowseDir(startPath);
  };

  const loadBrowseDir = async (dirPath) => {
    setBrowseLoading(true);
    try {
      const q = dirPath ? `?path=${encodeURIComponent(dirPath)}` : "";
      const res = await fetch(`/api/fs/browse${q}`);
      if (res.ok) {
        setBrowseData(await res.json());
      }
    } finally {
      setBrowseLoading(false);
    }
  };

  const submitJob = async (modeType = "transcribe") => {
    setErrorBanner("");
    setIsSubmitting(true);
    setUploadPct(0);

    try {
      const commonOpts = {
        language: spokenLang,
        preset,
        model_size: modelSize,
        beam_size: Number(beamSize),
        use_batched: Boolean(useBatched),
        batch_size: Number(batchSize),
        strict_zero_drop: Boolean(strictZeroDrop),
        isolate_bgm: modeType === "isolate_only" ? true : (modeType === "ocr" ? false : Boolean(isolateBgm)),
        demucs_model: demucsModel,
        detect_gender: modeType === "transcribe" ? Boolean(detectGender) : false,
        job_type: modeType,
        ocr_profile: ocrProfile,
        ocr_lang: ocrLang,
        ocr_fps: Number(ocrFps),
        ocr_conf_thresh: Number(ocrConf),
        ocr_roi: ocrRoi,
      };

      let createdJobs = [];
      if (inputTab === "local") {
        if (!localPath.trim()) {
          throw new Error("Please enter a local video/audio file or folder path.");
        }
        const res = await fetch("/api/jobs/local", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            file_path: localPath.trim(),
            folder_mode: folderMode,
            ...commonOpts,
          }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Failed to start local job");
        }
        const data = await res.json();
        createdJobs = data.jobs || (data.id ? [data] : []);
      } else {
        if (!selectedFile) {
          throw new Error("Please select a video or audio file first.");
        }
        const initForm = new FormData();
        initForm.append("filename", selectedFile.name);
        const initRes = await fetch("/api/upload/init", {
          method: "POST",
          body: initForm,
        });
        if (!initRes.ok) throw new Error("Failed to initialize chunked upload");
        const { upload_id, filename } = await initRes.json();

        const totalBytes = selectedFile.size;
        let offset = 0;
        while (offset < totalBytes) {
          const slice = selectedFile.slice(offset, offset + CHUNK_UPLOAD_BYTES);
          const chunkForm = new FormData();
          chunkForm.append("upload_id", upload_id);
          chunkForm.append("filename", filename);
          chunkForm.append("chunk", slice, filename);
          const chunkRes = await fetch("/api/upload/chunk", {
            method: "POST",
            body: chunkForm,
          });
          if (!chunkRes.ok) throw new Error("Chunk upload failed");
          offset += slice.size;
          setUploadPct(Math.round((offset / totalBytes) * 100));
        }

        const compRes = await fetch("/api/upload/complete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ upload_id, filename, ...commonOpts }),
        });
        if (!compRes.ok) {
          const err = await compRes.json().catch(() => ({}));
          throw new Error(err.detail || "Failed to start job");
        }
        createdJobs = [await compRes.json()];
      }

      if (createdJobs.length > 0) {
        setJobs((prev) => [...createdJobs, ...prev]);
        setActiveJobId(createdJobs[0].id);
        if (modeType === "transcribe" || modeType === "ocr") {
          setNavView("studio");
        }
      }
    } catch (err) {
      setErrorBanner(err.message || String(err));
    } finally {
      setIsSubmitting(false);
      setUploadPct(0);
    }
  };

  const loadOcrPreview = async () => {
    if (!localPath.trim()) {
      setErrorBanner("Enter or browse a local video/folder path first to preview a frame.");
      return;
    }
    setErrorBanner("");
    setOcrPreviewLoading(true);
    try {
      const url = `/api/ocr/preview?path=${encodeURIComponent(localPath.trim())}&t=${Number(ocrPreviewSec) || 0}&_=${Date.now()}`;
      const res = await fetch(url);
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || "Failed to load video frame preview");
      }
      const blob = await res.blob();
      setOcrPreviewUrl((prev) => {
        if (prev) URL.revokeObjectURL(prev);
        return URL.createObjectURL(blob);
      });
    } catch (err) {
      setErrorBanner(err.message || String(err));
    } finally {
      setOcrPreviewLoading(false);
    }
  };

  const handlePause = async (jobId) => {
    await fetch(`/api/jobs/${jobId}/pause`, { method: "POST" });
  };

  const handlePauseAll = async () => {
    await fetch("/api/jobs/pause-all", { method: "POST" });
    refreshDashboard();
  };

  const handleResume = async (jobId) => {
    await fetch(`/api/jobs/${jobId}/resume`, { method: "POST" });
    setActiveJobId(jobId);
    fetchJobDetail(jobId);
  };

  const handleDelete = async (jobId) => {
    await fetch(`/api/jobs/${jobId}`, { method: "DELETE" });
    setJobs((prev) => prev.filter((j) => j.id !== jobId));
    if (activeJobId === jobId) {
      setActiveJobId(null);
    }
    fetch("/api/stats").then((r) => r.json()).then(setStats).catch(() => {});
  };

  const handleDeleteAll = async () => {
    if (jobs.length === 0) return;
    if (!window.confirm(t.deleteAllConfirm)) return;
    const res = await fetch("/api/jobs", { method: "DELETE" });
    if (res.ok) {
      setJobs([]);
      setActiveJobId(null);
      setActiveJob(null);
      setSegments([]);
      setJobsPage(0);
      setIsolatedPage(0);
      fetch("/api/stats").then((r) => r.json()).then(setStats).catch(() => {});
    }
  };

  const seekTo = (sec) => {
    const el = mediaRef.current;
    if (!el) return;
    el.currentTime = Math.max(0, sec);
    el.play().catch(() => {});
  };

  const switchStem = (nextStem) => {
    const prevTime = mediaRef.current?.currentTime || 0;
    const wasPlaying = mediaRef.current && !mediaRef.current.paused;
    setStemSource(nextStem);
    setTimeout(() => {
      if (mediaRef.current) {
        mediaRef.current.currentTime = prevTime;
        if (wasPlaying) mediaRef.current.play().catch(() => {});
      }
    }, 80);
  };

  const saveEditSegment = async (segId) => {
    if (!activeJob) return;
    const res = await fetch(`/api/jobs/${activeJob.id}/segments/${segId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: editingText }),
    });
    if (res.ok) {
      const updated = await res.json();
      setSegments((prev) => prev.map((s) => (s.id === segId ? updated : s)));
      setEditingSegId(null);
    }
  };

  const filteredSegments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return segments;
    return segments.filter((s) => s.text.toLowerCase().includes(q));
  }, [segments, searchQuery]);

  const totalPages = Math.max(1, Math.ceil(filteredSegments.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages - 1);
  const pagedSegments = useMemo(() => {
    const start = safePage * PAGE_SIZE;
    return filteredSegments.slice(start, start + PAGE_SIZE);
  }, [filteredSegments, safePage]);

  const totalJobPages = Math.max(1, Math.ceil(jobs.length / JOBS_PAGE_SIZE));
  const safeJobsPage = Math.min(jobsPage, totalJobPages - 1);
  const pagedJobs = useMemo(() => {
    const start = safeJobsPage * JOBS_PAGE_SIZE;
    return jobs.slice(start, start + JOBS_PAGE_SIZE);
  }, [jobs, safeJobsPage]);

  const activeSegIndex = useMemo(() => {
    if (!filteredSegments.length) return -1;
    let lo = 0;
    let hi = filteredSegments.length - 1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      const seg = filteredSegments[mid];
      if (currentTime < seg.start_sec) {
        hi = mid - 1;
      } else if (currentTime > seg.end_sec) {
        lo = mid + 1;
      } else {
        return mid;
      }
    }
    return -1;
  }, [filteredSegments, currentTime]);

  useEffect(() => {
    if (!autoFollow || activeSegIndex < 0) return;
    const targetPage = Math.floor(activeSegIndex / PAGE_SIZE);
    if (targetPage !== safePage) {
      setPage(targetPage);
    } else if (activeSegRowRef.current) {
      activeSegRowRef.current.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [activeSegIndex, autoFollow, safePage]);

  const hw = systemInfo?.hardware;
  const activeMediaSrc = useMemo(() => {
    if (!activeJob) return "";
    if (stemSource === "vocals") return `/api/jobs/${activeJob.id}/stem/vocals`;
    if (stemSource === "bgm") return `/api/jobs/${activeJob.id}/stem/bgm`;
    return `/api/jobs/${activeJob.id}/media`;
  }, [activeJob, stemSource]);

  const hasDemucsStems = Boolean(activeJob?.vocals_path || activeJob?.bgm_path);
  const hasActiveJobs = useMemo(
    () => jobs.some((j) => ["queued", "extracting", "running"].includes(j.status)),
    [jobs]
  );
  const isolatedJobs = useMemo(
    () => jobs.filter((j) => j.isolate_bgm || j.vocals_path || j.job_type === "isolate_only"),
    [jobs]
  );

  const totalIsolatedPages = Math.max(1, Math.ceil(isolatedJobs.length / ISOLATED_PAGE_SIZE));
  const safeIsolatedPage = Math.min(isolatedPage, totalIsolatedPages - 1);
  const pagedIsolatedJobs = useMemo(() => {
    const start = safeIsolatedPage * ISOLATED_PAGE_SIZE;
    return isolatedJobs.slice(start, start + ISOLATED_PAGE_SIZE);
  }, [isolatedJobs, safeIsolatedPage]);

  const renderSourceSelector = () => (
    <div className="space-y-3">
      <div role="tablist" className="tabs tabs-box w-full">
        <button
          type="button"
          role="tab"
          className={`tab flex-1 ${inputTab === "local" ? "tab-active" : ""}`}
          onClick={() => setInputTab("local")}
        >
          <FolderOpen className="w-4 h-4 mr-1" />
          {t.tabLocal}
        </button>
        <button
          type="button"
          role="tab"
          className={`tab flex-1 ${inputTab === "upload" ? "tab-active" : ""}`}
          onClick={() => setInputTab("upload")}
        >
          <Upload className="w-4 h-4 mr-1" />
          {t.tabUpload}
        </button>
      </div>

      {inputTab === "local" ? (
        <div className="space-y-2">
          <fieldset className="fieldset">
            <legend className="fieldset-legend">{t.localPathLabel}</legend>
            <div className="flex gap-2">
              <input
                type="text"
                className="input w-full"
                placeholder={t.localPathPlaceholder}
                value={localPath}
                onChange={(e) => setLocalPath(e.target.value)}
              />
              <button
                type="button"
                className="btn btn-outline shrink-0"
                onClick={() => openBrowseModal(localPath)}
              >
                <FolderOpen className="w-4 h-4" />
                {t.browseBtn}
              </button>
            </div>
          </fieldset>
          <fieldset className="fieldset">
            <legend className="fieldset-legend">{t.folderModeLabel}</legend>
            <select
              className="select select-sm w-full"
              value={folderMode}
              onChange={(e) => setFolderMode(e.target.value)}
            >
              <option value="merge">{t.folderModeMerge}</option>
              <option value="queue">{t.folderModeQueue}</option>
            </select>
          </fieldset>
        </div>
      ) : (
        <fieldset className="fieldset">
          <legend className="fieldset-legend">{t.dropHint}</legend>
          <input
            type="file"
            accept="video/*,audio/*,.mkv,.flv,.ts,.m4a,.ogg"
            className="file-input w-full"
            onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
          />
          <p className="label whitespace-normal">{t.dropNote}</p>
          {selectedFile && (
            <span className="badge badge-soft badge-info mt-1">
              {selectedFile.name} ({(selectedFile.size / (1024 * 1024)).toFixed(1)} MB)
            </span>
          )}
        </fieldset>
      )}
    </div>
  );

  return (
    <div className="drawer lg:drawer-open min-h-screen bg-base-200 text-base-content">
      <input id="admin-drawer" type="checkbox" className="drawer-toggle" />

      {/* Main Content Area */}
      <div className="drawer-content flex flex-col min-w-0">
        {/* Admin Top Navbar */}
        <div className="navbar bg-base-100 border-b border-base-300 px-4 sticky top-0 z-20">
          <div className="navbar-start gap-2">
            <label
              htmlFor="admin-drawer"
              className="btn btn-ghost btn-square drawer-button lg:hidden"
            >
              <Menu className="w-5 h-5" />
            </label>
            <div className="font-semibold text-base truncate">
              {navView === "overview" && t.navOverview}
              {navView === "create" && t.navCreate}
              {navView === "studio" && t.navStudio}
              {navView === "isolator" && t.navIsolator}
              {navView === "ocr" && t.navOcr}
            </div>
          </div>

          <div className="navbar-end gap-2">
            {hw && (
              <span className="badge badge-soft badge-info hidden sm:inline-flex">
                {hw.has_cuda
                  ? `GPU: ${hw.gpu_name || "CUDA"}`
                  : `CPU ${hw.physical_cores}C • ${hw.total_ram_gb}GB RAM`}
              </span>
            )}
            <button
              type="button"
              className="btn btn-sm btn-ghost btn-square"
              title={t.themeLabel}
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
            >
              {theme === "dark" ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
            <button
              type="button"
              className="btn btn-sm btn-ghost"
              onClick={() => setLangUI((prev) => (prev === "km" ? "en" : "km"))}
            >
              {t.langToggle}
            </button>
          </div>
        </div>

        {/* Page Body */}
        <main className="p-4 lg:p-6 space-y-4 max-w-7xl w-full mx-auto">
          {errorBanner && (
            <div role="alert" className="alert alert-error">
              <span>{errorBanner}</span>
              <button
                type="button"
                className="btn btn-xs btn-ghost"
                onClick={() => setErrorBanner("")}
              >
                ✕
              </button>
            </div>
          )}

          {/* VIEW 1: ADMIN DASHBOARD OVERVIEW */}
          {navView === "overview" && (
            <div className="space-y-4">
              {/* KPI Stats Row */}
              <div className="stats stats-vertical md:stats-horizontal bg-base-100 border border-base-300 w-full">
                <div className="stat">
                  <div className="stat-figure text-info">
                    <Activity className="w-6 h-6" />
                  </div>
                  <div className="stat-title">{t.kpiTotalJobs}</div>
                  <div className="stat-value text-2xl">{stats?.total_jobs ?? jobs.length}</div>
                  <div className="stat-desc">Active: {stats?.active_jobs ?? 0}</div>
                </div>
                <div className="stat">
                  <div className="stat-figure text-success">
                    <FileAudio className="w-6 h-6" />
                  </div>
                  <div className="stat-title">{t.kpiTotalHours}</div>
                  <div className="stat-value text-2xl">
                    {formatClock(stats?.total_duration_sec || 0)}
                  </div>
                  <div className="stat-desc">
                    Completed: {stats?.completed_jobs ?? 0}
                  </div>
                </div>
                <div className="stat">
                  <div className="stat-figure text-warning">
                    <Zap className="w-6 h-6" />
                  </div>
                  <div className="stat-title">{t.kpiAvgSpeed}</div>
                  <div className="stat-value text-2xl">
                    {stats?.avg_speed_factor ? `${stats.avg_speed_factor}x` : "—"}
                  </div>
                  <div className="stat-desc">Whisper Zero-Drop</div>
                </div>
                <div className="stat">
                  <div className="stat-figure text-accent">
                    <Music className="w-6 h-6" />
                  </div>
                  <div className="stat-title">{t.kpiBgmIsolated}</div>
                  <div className="stat-value text-2xl">
                    {stats?.bgm_isolated_jobs ?? isolatedJobs.length}
                  </div>
                  <div className="stat-desc">Demucs Stems</div>
                </div>
              </div>

              {/* Hardware Telemetry Strip */}
              {hw && (
                <div className="card bg-base-100 border border-base-300">
                  <div className="card-body p-4 flex-row flex-wrap items-center justify-between gap-4">
                    <div className="flex flex-wrap items-center gap-4 text-sm">
                      <span className="flex items-center gap-1.5">
                        <Cpu className="w-4 h-4 text-info" />
                        <strong>{hw.physical_cores}C/{hw.logical_cores}T</strong> {hw.cpu_name}
                      </span>
                      <span className="flex items-center gap-1.5">
                        <HardDrive className="w-4 h-4 text-success" />
                        <strong>{hw.total_ram_gb} GB</strong> RAM (Free {hw.available_ram_gb} GB)
                      </span>
                      <span className="flex items-center gap-1.5">
                        <ShieldCheck className="w-4 h-4 text-accent" />
                        {t.recommendedTier}: <strong className="uppercase">{hw.recommended_tier}</strong>
                      </span>
                    </div>
                    <div className="flex gap-2">
                      <button
                        type="button"
                        className="btn btn-sm btn-outline"
                        onClick={() => setNavView("isolator")}
                      >
                        <AudioLines className="w-4 h-4" />
                        {t.navIsolator}
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-primary"
                        onClick={() => setNavView("create")}
                      >
                        <PlusCircle className="w-4 h-4" />
                        {t.navCreate}
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {/* Admin Jobs Table */}
              <div className="card bg-base-100 border border-base-300">
                <div className="card-body p-4">
                  <div className="flex items-center justify-between mb-2">
                    <h2 className="card-title text-base">
                      {t.navOverview}
                      {jobs.length > 0 && (
                        <span className="badge badge-sm badge-ghost font-mono">{jobs.length}</span>
                      )}
                    </h2>
                    <div className="flex items-center gap-2">
                      {hasActiveJobs && (
                        <button
                          type="button"
                          className="btn btn-xs btn-outline btn-warning gap-1"
                          onClick={handlePauseAll}
                        >
                          <Pause className="w-3.5 h-3.5" />
                          {t.pauseAllBtn}
                        </button>
                      )}
                      {jobs.length > 0 && (
                        <button
                          type="button"
                          className="btn btn-xs btn-outline btn-error gap-1"
                          onClick={handleDeleteAll}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                          {t.deleteAllBtn}
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn btn-xs btn-ghost"
                        onClick={refreshDashboard}
                      >
                        <RefreshCw className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  {jobs.length === 0 ? (
                    <div className="py-12 text-center text-sm text-base-content/60">
                      {t.noJobs}
                    </div>
                  ) : (
                    <div className="overflow-x-auto">
                      <table className="table table-zebra table-sm">
                        <thead>
                          <tr>
                            <th>{t.tableColName}</th>
                            <th>{t.tableColType}</th>
                            <th>{t.tableColModel}</th>
                            <th>{t.tableColDuration}</th>
                            <th>{t.tableColProgress}</th>
                            <th>{t.tableColStatus}</th>
                            <th className="text-right">{t.tableColActions}</th>
                          </tr>
                        </thead>
                        <tbody>
                          {pagedJobs.map((job) => {
                            const pct = Math.round((job.progress || 0) * 100);
                            const typeLabel =
                              job.job_type === "ocr"
                                ? t.typeOcr
                                : job.job_type === "isolate_only"
                                ? t.typeIsolateOnly
                                : job.isolate_bgm
                                ? t.typeTranscribeBgm
                                : t.typeTranscribe;
                            return (
                              <tr key={job.id} className="hover">
                                <td className="max-w-xs truncate font-medium">
                                  {job.filename}
                                </td>
                                <td>
                                  <span className="badge badge-xs badge-soft">
                                    {typeLabel}
                                  </span>
                                </td>
                                <td className="font-mono text-xs">
                                  {job.job_type === "isolate_only"
                                    ? job.demucs_model || "htdemucs"
                                    : job.model_size}
                                </td>
                                <td className="font-mono text-xs">
                                  {job.duration_sec > 0 ? formatClock(job.duration_sec) : "—"}
                                </td>
                                <td className="w-36">
                                  <div className="flex items-center gap-2">
                                    <progress
                                      className="progress progress-info w-20"
                                      value={pct}
                                      max="100"
                                    />
                                    <span className="text-xs font-mono">{pct}%</span>
                                  </div>
                                </td>
                                <td>
                                  <StatusBadge status={job.status} stage={job.stage} t={t} />
                                </td>
                                <td className="text-right">
                                  <div className="flex justify-end gap-1">
                                    <button
                                      type="button"
                                      className="btn btn-xs btn-outline"
                                      onClick={() => {
                                        setActiveJobId(job.id);
                                        setNavView(
                                          job.job_type === "isolate_only" ? "isolator" : "studio"
                                        );
                                      }}
                                    >
                                      {t.openStudio}
                                    </button>
                                    {["running", "extracting", "queued"].includes(job.status) && (
                                      <button
                                        type="button"
                                        className="btn btn-xs btn-ghost"
                                        onClick={() => handlePause(job.id)}
                                      >
                                        <Pause className="w-3.5 h-3.5" />
                                      </button>
                                    )}
                                    {["paused", "error"].includes(job.status) && (
                                      <button
                                        type="button"
                                        className="btn btn-xs btn-ghost"
                                        onClick={() => handleResume(job.id)}
                                      >
                                        <Play className="w-3.5 h-3.5" />
                                      </button>
                                    )}
                                    <button
                                      type="button"
                                      className="btn btn-xs btn-ghost text-error"
                                      onClick={() => handleDelete(job.id)}
                                    >
                                      <Trash2 className="w-3.5 h-3.5" />
                                    </button>
                                  </div>
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                      {totalJobPages > 1 && (
                        <div className="flex items-center justify-between pt-3 px-1">
                          <span className="text-xs text-base-content/60 font-mono">
                            {safeJobsPage * JOBS_PAGE_SIZE + 1}–{Math.min((safeJobsPage + 1) * JOBS_PAGE_SIZE, jobs.length)} / {jobs.length}
                          </span>
                          <div className="join">
                            <button
                              type="button"
                              className="join-item btn btn-xs"
                              disabled={safeJobsPage === 0}
                              onClick={() => setJobsPage((p) => Math.max(0, p - 1))}
                            >
                              {t.pagePrev}
                            </button>
                            <span className="join-item btn btn-xs btn-ghost no-animation font-mono">
                              {safeJobsPage + 1} / {totalJobPages}
                            </span>
                            <button
                              type="button"
                              className="join-item btn btn-xs"
                              disabled={safeJobsPage >= totalJobPages - 1}
                              onClick={() => setJobsPage((p) => Math.min(totalJobPages - 1, p + 1))}
                            >
                              {t.pageNext}
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {/* VIEW 2: NEW TRANSCRIPTION + OPTIONAL DEMUCS */}
          {navView === "create" && (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                submitJob("transcribe");
              }}
              className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start"
            >
              <div className="lg:col-span-6 card bg-base-100 border border-base-300">
                <div className="card-body p-4 space-y-3">
                  <h2 className="card-title text-base">{t.inputTitle}</h2>
                  {renderSourceSelector()}
                </div>
              </div>

              <div className="lg:col-span-6 card bg-base-100 border border-base-300">
                <div className="card-body p-4 space-y-3">
                  <h2 className="card-title text-base">{t.settingsTitle}</h2>

                  <fieldset className="fieldset">
                    <legend className="fieldset-legend">{t.presetLabel}</legend>
                    <select
                      className="select w-full"
                      value={preset}
                      onChange={(e) => handlePresetChange(e.target.value)}
                    >
                      <option value="auto">{t.presetAuto}</option>
                      <option value="low">{t.presetLow}</option>
                      <option value="balanced">{t.presetBalanced}</option>
                      <option value="high">{t.presetHigh}</option>
                    </select>
                  </fieldset>

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    <fieldset className="fieldset">
                      <legend className="fieldset-legend">{t.modelLabel}</legend>
                      <select
                        className="select select-sm w-full"
                        value={modelSize}
                        onChange={(e) => setModelSize(e.target.value)}
                      >
                        {MODEL_OPTIONS.map((m) => (
                          <option key={m.id} value={m.id}>
                            {m.label}
                          </option>
                        ))}
                      </select>
                    </fieldset>
                    <fieldset className="fieldset">
                      <legend className="fieldset-legend">{t.languageLabel}</legend>
                      <select
                        className="select select-sm w-full"
                        value={spokenLang}
                        onChange={(e) => setSpokenLang(e.target.value)}
                      >
                        {WHISPER_LANGUAGES.map((l) => (
                          <option key={l.code} value={l.code}>
                            {l.label}
                          </option>
                        ))}
                      </select>
                    </fieldset>
                  </div>

                  <label className="flex items-start gap-3 cursor-pointer p-2.5 rounded-box bg-base-200">
                    <input
                      type="checkbox"
                      className="toggle toggle-success toggle-sm mt-0.5"
                      checked={strictZeroDrop}
                      onChange={(e) => setStrictZeroDrop(e.target.checked)}
                    />
                    <div className="text-xs">
                      <div className="font-semibold">{t.strictZeroDrop}</div>
                      <div className="text-base-content/60">{t.strictZeroDropDesc}</div>
                    </div>
                  </label>

                  <label className="flex items-start gap-3 cursor-pointer p-2.5 rounded-box bg-base-200">
                    <input
                      type="checkbox"
                      className="toggle toggle-info toggle-sm mt-0.5"
                      checked={useBatched}
                      onChange={(e) => setUseBatched(e.target.checked)}
                    />
                    <div className="text-xs">
                      <div className="font-semibold">{t.batchedMode}</div>
                      <div className="text-base-content/60">{t.batchedModeDesc}</div>
                    </div>
                  </label>

                  <label className="flex items-start gap-3 cursor-pointer p-2.5 rounded-box bg-base-200">
                    <input
                      type="checkbox"
                      className="toggle toggle-primary toggle-sm mt-0.5"
                      checked={detectGender}
                      onChange={(e) => setDetectGender(e.target.checked)}
                    />
                    <div className="text-xs">
                      <div className="font-semibold">{t.detectGenderToggle}</div>
                      <div className="text-base-content/60">{t.detectGenderDesc}</div>
                    </div>
                  </label>

                  {/* Demucs BGM Isolation Option */}
                  <div className="p-3 rounded-box bg-base-200 space-y-2 border border-base-300">
                    <label className="flex items-start gap-3 cursor-pointer">
                      <input
                        type="checkbox"
                        className="toggle toggle-accent toggle-sm mt-0.5"
                        checked={isolateBgm}
                        onChange={(e) => setIsolateBgm(e.target.checked)}
                      />
                      <div className="text-xs">
                        <div className="font-semibold flex items-center gap-1.5">
                          <AudioLines className="w-3.5 h-3.5 text-accent" />
                          {t.isolateBgmToggle}
                        </div>
                        <div className="text-base-content/60">{t.isolateBgmDesc}</div>
                      </div>
                    </label>
                    {isolateBgm && (
                      <fieldset className="fieldset pt-1">
                        <legend className="fieldset-legend">{t.demucsModelLabel}</legend>
                        <select
                          className="select select-sm w-full"
                          value={demucsModel}
                          onChange={(e) => setDemucsModel(e.target.value)}
                        >
                          {DEMUCS_MODELS.map((dm) => (
                            <option key={dm.id} value={dm.id}>
                              {dm.label}
                            </option>
                          ))}
                        </select>
                      </fieldset>
                    )}
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <fieldset className="fieldset">
                      <legend className="fieldset-legend">{t.beamSizeLabel}</legend>
                      <input
                        type="number"
                        min={1}
                        max={8}
                        className="input input-sm w-full"
                        value={beamSize}
                        onChange={(e) => setBeamSize(e.target.value)}
                      />
                    </fieldset>
                    <fieldset className="fieldset">
                      <legend className="fieldset-legend">{t.batchSizeLabel}</legend>
                      <input
                        type="number"
                        min={1}
                        max={32}
                        disabled={!useBatched}
                        className="input input-sm w-full"
                        value={batchSize}
                        onChange={(e) => setBatchSize(e.target.value)}
                      />
                    </fieldset>
                  </div>

                  {isSubmitting && uploadPct > 0 && (
                    <div className="space-y-1">
                      <div className="text-xs flex justify-between">
                        <span>{t.uploading}</span>
                        <span>{uploadPct}%</span>
                      </div>
                      <progress
                        className="progress progress-info w-full"
                        value={uploadPct}
                        max="100"
                      />
                    </div>
                  )}

                  <button
                    type="submit"
                    className="btn btn-primary w-full"
                    disabled={isSubmitting}
                  >
                    <FileAudio className="w-4 h-4" />
                    {isSubmitting ? t.uploading : t.startBtn}
                  </button>
                </div>
              </div>
            </form>
          )}

          {/* VIEW 3: TRANSCRIPT & STEM STUDIO */}
          {navView === "studio" && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
              {/* Compact Job Switcher List */}
              <div className="lg:col-span-3 card bg-base-100 border border-base-300">
                <div className="card-body p-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <h3 className="font-semibold text-sm">
                      {t.kpiTotalJobs} ({jobs.length})
                    </h3>
                    <div className="flex items-center gap-1">
                      {hasActiveJobs && (
                        <button
                          type="button"
                          className="btn btn-xs btn-ghost text-warning"
                          title={t.pauseAllBtn}
                          onClick={handlePauseAll}
                        >
                          <Pause className="w-3.5 h-3.5" />
                        </button>
                      )}
                      {jobs.length > 0 && (
                        <button
                          type="button"
                          className="btn btn-xs btn-ghost text-error"
                          title={t.deleteAllBtn}
                          onClick={handleDeleteAll}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                      <button
                        type="button"
                        className="btn btn-xs btn-ghost"
                        onClick={refreshDashboard}
                      >
                        <RefreshCw className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                  <div className="space-y-1.5 max-h-[38rem] overflow-y-auto">
                    {pagedJobs.map((job) => {
                      const pct = Math.round((job.progress || 0) * 100);
                      return (
                        <div
                          key={job.id}
                          onClick={() => setActiveJobId(job.id)}
                          className={`p-2.5 rounded-box border cursor-pointer transition ${
                            job.id === activeJobId
                              ? "border-primary bg-base-200"
                              : "border-base-300 hover:bg-base-200/60"
                          }`}
                        >
                          <div className="text-xs font-medium truncate">{job.filename}</div>
                          <div className="flex items-center justify-between mt-1">
                            <StatusBadge status={job.status} stage={job.stage} t={t} />
                            <span className="text-xs font-mono">{pct}%</span>
                          </div>
                        </div>
                      );
                    })}
                  </div>
                  {totalJobPages > 1 && (
                    <div className="flex items-center justify-between pt-2 border-t border-base-300">
                      <button
                        type="button"
                        className="btn btn-xs btn-ghost"
                        disabled={safeJobsPage === 0}
                        onClick={() => setJobsPage((p) => Math.max(0, p - 1))}
                      >
                        {t.pagePrev}
                      </button>
                      <span className="text-xs font-mono text-base-content/70">
                        {safeJobsPage + 1} / {totalJobPages}
                      </span>
                      <button
                        type="button"
                        className="btn btn-xs btn-ghost"
                        disabled={safeJobsPage >= totalJobPages - 1}
                        onClick={() => setJobsPage((p) => Math.min(totalJobPages - 1, p + 1))}
                      >
                        {t.pageNext}
                      </button>
                    </div>
                  )}
                </div>
              </div>

              {/* Main Studio Panel */}
              <div className="lg:col-span-9 space-y-4">
                {activeJob ? (
                  <>
                    <div className="card bg-base-100 border border-base-300">
                      <div className="card-body p-4 space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="min-w-0">
                            <h2 className="card-title text-base truncate">{activeJob.filename}</h2>
                            <div className="flex flex-wrap gap-2 mt-1 items-center text-xs">
                              <StatusBadge status={activeJob.status} stage={activeJob.stage} t={t} />
                              {activeJob.detected_language && (
                                <span className="badge badge-xs badge-soft badge-accent">
                                  Lang: {activeJob.detected_language}
                                </span>
                              )}
                              {activeJob.isolate_bgm && (
                                <span className="badge badge-xs badge-soft badge-info">
                                  Demucs: {activeJob.demucs_model || "htdemucs"}
                                </span>
                              )}
                            </div>
                          </div>
                          <div className="flex gap-2">
                            {["running", "extracting", "queued"].includes(activeJob.status) && (
                              <button
                                type="button"
                                className="btn btn-sm btn-warning btn-soft"
                                onClick={() => handlePause(activeJob.id)}
                              >
                                <Pause className="w-4 h-4" />
                                {t.pauseBtn}
                              </button>
                            )}
                            {["paused", "error"].includes(activeJob.status) && (
                              <button
                                type="button"
                                className="btn btn-sm btn-success btn-soft"
                                onClick={() => handleResume(activeJob.id)}
                              >
                                <Play className="w-4 h-4" />
                                {t.resumeBtn}
                              </button>
                            )}
                            <button
                              type="button"
                              className="btn btn-sm btn-error btn-ghost"
                              onClick={() => handleDelete(activeJob.id)}
                            >
                              <Trash2 className="w-4 h-4" />
                            </button>
                          </div>
                        </div>

                        <div className="space-y-1">
                          <div className="flex justify-between text-xs text-base-content/70">
                            <span>
                              {formatClock(activeJob.processed_sec)} /{" "}
                              {formatClock(activeJob.duration_sec)}
                            </span>
                            <span>{Math.round((activeJob.progress || 0) * 100)}%</span>
                          </div>
                          <progress
                            className="progress progress-info w-full"
                            value={Math.round((activeJob.progress || 0) * 100)}
                            max="100"
                          />
                        </div>

                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                          <div className="p-2 rounded-box bg-base-200">
                            <div className="text-base-content/60">{t.speedLabel}</div>
                            <div className="font-bold text-sm">
                              {activeJob.speed_factor ? `${activeJob.speed_factor}x` : "—"}
                            </div>
                          </div>
                          <div className="p-2 rounded-box bg-base-200">
                            <div className="text-base-content/60">{t.etaLabel}</div>
                            <div className="font-bold text-sm">
                              {activeJob.eta_sec != null ? formatClock(activeJob.eta_sec) : "—"}
                            </div>
                          </div>
                          <div className="p-2 rounded-box bg-base-200">
                            <div className="text-base-content/60">{t.chunksLabel}</div>
                            <div className="font-bold text-sm">
                              {activeJob.completed_chunks || 0} / {activeJob.total_chunks || 0}
                            </div>
                          </div>
                          <div className="p-2 rounded-box bg-base-200">
                            <div className="text-base-content/60">{t.segmentsLabel}</div>
                            <div className="font-bold text-sm">{segments.length}</div>
                          </div>
                        </div>
                      </div>
                    </div>

                    {/* Media + Demucs Stem Switcher Player */}
                    <div className="card bg-base-100 border border-base-300">
                      <div className="card-body p-3 space-y-2">
                        {hasDemucsStems && (
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div role="tablist" className="tabs tabs-box tabs-sm">
                              <button
                                type="button"
                                role="tab"
                                className={`tab ${stemSource === "original" ? "tab-active" : ""}`}
                                onClick={() => switchStem("original")}
                              >
                                {t.stemOriginal}
                              </button>
                              <button
                                type="button"
                                role="tab"
                                className={`tab ${stemSource === "vocals" ? "tab-active" : ""}`}
                                onClick={() => switchStem("vocals")}
                              >
                                <Mic className="w-3.5 h-3.5 mr-1" />
                                {t.stemVocals}
                              </button>
                              <button
                                type="button"
                                role="tab"
                                className={`tab ${stemSource === "bgm" ? "tab-active" : ""}`}
                                onClick={() => switchStem("bgm")}
                              >
                                <Music className="w-3.5 h-3.5 mr-1" />
                                {t.stemBgm}
                              </button>
                            </div>
                            <div className="flex gap-1.5">
                              <a
                                href={`/api/jobs/${activeJob.id}/stem/vocals?download=1`}
                                className="btn btn-xs btn-outline"
                              >
                                <Download className="w-3 h-3" />
                                {t.downloadVocals}
                              </a>
                              <a
                                href={`/api/jobs/${activeJob.id}/stem/bgm?download=1`}
                                className="btn btn-xs btn-outline"
                              >
                                <Download className="w-3 h-3" />
                                {t.downloadBgm}
                              </a>
                            </div>
                          </div>
                        )}

                        <video
                          ref={mediaRef}
                          key={`${activeJob.id}-${stemSource}`}
                          controls
                          preload="metadata"
                          className="w-full max-h-72 rounded-box bg-neutral"
                          src={activeMediaSrc}
                          onTimeUpdate={(e) => setCurrentTime(e.currentTarget.currentTime)}
                        />
                      </div>
                    </div>

                    {/* Transcript Editor & Exporters */}
                    <div className="card bg-base-100 border border-base-300">
                      <div className="card-body p-4 space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <label className="input input-sm flex items-center gap-2 flex-1 min-w-52">
                            <Search className="w-4 h-4 opacity-60" />
                            <input
                              type="text"
                              placeholder={t.searchPlaceholder}
                              value={searchQuery}
                              onChange={(e) => {
                                setSearchQuery(e.target.value);
                                setPage(0);
                              }}
                            />
                          </label>
                          <div className="flex flex-wrap items-center gap-3">
                            <label className="flex items-center gap-1.5 text-xs cursor-pointer">
                              <input
                                type="checkbox"
                                className="toggle toggle-xs"
                                checked={autoFollow}
                                onChange={(e) => setAutoFollow(e.target.checked)}
                              />
                              <span>{t.autoScrollLabel}</span>
                            </label>
                            <label className="flex items-center gap-1.5 text-xs cursor-pointer">
                              <input
                                type="checkbox"
                                className="toggle toggle-xs"
                                checked={showWordChips}
                                onChange={(e) => setShowWordChips(e.target.checked)}
                              />
                              <span>{t.wordChipsLabel}</span>
                            </label>
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-1.5">
                          <span className="text-xs text-base-content/60 mr-1 flex items-center gap-1">
                            <Download className="w-3.5 h-3.5" />
                            {t.exportLabel}:
                          </span>
                          {[
                            ["srt", "SRT"],
                            ["vtt", "VTT"],
                            ["txt_ts", "TXT (Time)"],
                            ["txt", "TXT (Clean)"],
                            ["json", "JSON (Words)"],
                            ["csv", "CSV"],
                          ].map(([fmt, label]) => (
                            <a
                              key={fmt}
                              href={`/api/jobs/${activeJob.id}/export/${fmt}`}
                              className="btn btn-xs btn-outline"
                            >
                              {label}
                            </a>
                          ))}
                        </div>

                        <div className="text-xs text-base-content/50">{t.clickToSeek}</div>

                        {pagedSegments.length === 0 ? (
                          <div className="py-10 text-center text-sm text-base-content/60">
                            {t.emptyTranscript}
                          </div>
                        ) : (
                          <div className="space-y-2 max-h-[32rem] overflow-y-auto pr-1">
                            {pagedSegments.map((seg, idx) => {
                              const globalIdx = safePage * PAGE_SIZE + idx;
                              const isPlaying = globalIdx === activeSegIndex;
                              const isEditing = editingSegId === seg.id;
                              return (
                                <div
                                  key={seg.id || `${seg.chunk_index}-${seg.segment_index}-${idx}`}
                                  ref={isPlaying ? activeSegRowRef : null}
                                  className={`p-3 rounded-box border transition ${
                                    isPlaying
                                      ? "border-primary bg-primary/10"
                                      : "border-base-300 bg-base-200/40 hover:bg-base-200"
                                  }`}
                                >
                                  <div className="flex items-start gap-3">
                                    <button
                                      type="button"
                                      className="badge badge-sm badge-soft font-mono shrink-0 mt-0.5 cursor-pointer"
                                      onClick={() => seekTo(seg.start_sec)}
                                    >
                                      {formatMsClock(seg.start_sec)}
                                    </button>
                                    <div className="flex-1 min-w-0">
                                      {isEditing ? (
                                        <div className="space-y-2">
                                          <textarea
                                            className="textarea textarea-sm w-full"
                                            rows={2}
                                            value={editingText}
                                            onChange={(e) => setEditingText(e.target.value)}
                                          />
                                          <div className="flex gap-2">
                                            <button
                                              type="button"
                                              className="btn btn-xs btn-success"
                                              onClick={() => saveEditSegment(seg.id)}
                                            >
                                              {t.saveBtn}
                                            </button>
                                            <button
                                              type="button"
                                              className="btn btn-xs btn-ghost"
                                              onClick={() => setEditingSegId(null)}
                                            >
                                              {t.cancelBtn}
                                            </button>
                                          </div>
                                        </div>
                                      ) : (
                                        <div
                                          className="text-sm leading-relaxed cursor-pointer"
                                          onClick={() => seekTo(seg.start_sec)}
                                          onDoubleClick={() => {
                                            if (seg.id) {
                                              setEditingSegId(seg.id);
                                              setEditingText(seg.text);
                                            }
                                          }}
                                        >
                                          {showWordChips &&
                                          Array.isArray(seg.words) &&
                                          seg.words.length > 0 ? (
                                            <span className="flex flex-wrap gap-x-1 gap-y-0.5">
                                              {seg.words.map((w, wi) => {
                                                const wordActive =
                                                  currentTime >= w.start && currentTime <= w.end;
                                                return (
                                                  <span
                                                    key={wi}
                                                    title={`${formatMsClock(w.start)} -> ${formatMsClock(w.end)}`}
                                                    onClick={(ev) => {
                                                      ev.stopPropagation();
                                                      seekTo(w.start);
                                                    }}
                                                    className={`rounded px-0.5 transition ${
                                                      wordActive
                                                        ? "bg-primary text-primary-content font-semibold"
                                                        : "hover:bg-base-300"
                                                    }`}
                                                  >
                                                    {w.word.trim()}
                                                  </span>
                                                );
                                              })}
                                            </span>
                                          ) : (
                                            seg.text
                                          )}
                                        </div>
                                      )}
                                    </div>
                                    <span className="text-xs font-mono text-base-content/50 shrink-0 hidden sm:inline">
                                      {formatMsClock(seg.end_sec)}
                                    </span>
                                  </div>
                                </div>
                              );
                            })}
                          </div>
                        )}

                        {totalPages > 1 && (
                          <div className="flex items-center justify-between pt-2 border-t border-base-300">
                            <button
                              type="button"
                              className="btn btn-xs"
                              disabled={safePage === 0}
                              onClick={() => setPage((p) => Math.max(0, p - 1))}
                            >
                              {t.pagePrev}
                            </button>
                            <span className="text-xs text-base-content/70">
                              {safePage + 1} / {totalPages} ({filteredSegments.length})
                            </span>
                            <button
                              type="button"
                              className="btn btn-xs"
                              disabled={safePage >= totalPages - 1}
                              onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
                            >
                              {t.pageNext}
                            </button>
                          </div>
                        )}
                      </div>
                    </div>
                  </>
                ) : (
                  <div className="card bg-base-100 border border-base-300">
                    <div className="card-body items-center text-center py-20">
                      <FileAudio className="w-12 h-12 text-base-content/30" />
                      <p className="text-sm text-base-content/60">{t.noJobs}</p>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

          {/* VIEW 4: DEDICATED DEMUCS BGM ISOLATOR */}
          {navView === "isolator" && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  submitJob("isolate_only");
                }}
                className="lg:col-span-5 card bg-base-100 border border-base-300"
              >
                <div className="card-body p-4 space-y-3">
                  <div className="flex items-center gap-2">
                    <AudioLines className="w-5 h-5 text-accent" />
                    <h2 className="card-title text-base">{t.isolatorTitle}</h2>
                  </div>
                  <p className="text-xs text-base-content/70">{t.isolatorSubtitle}</p>

                  {renderSourceSelector()}

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    <fieldset className="fieldset">
                      <legend className="fieldset-legend">{t.demucsModelLabel}</legend>
                      <select
                        className="select select-sm w-full"
                        value={demucsModel}
                        onChange={(e) => setDemucsModel(e.target.value)}
                      >
                        {DEMUCS_MODELS.map((dm) => (
                          <option key={dm.id} value={dm.id}>
                            {dm.label}
                          </option>
                        ))}
                      </select>
                    </fieldset>
                    <fieldset className="fieldset">
                      <legend className="fieldset-legend">{t.presetLabel}</legend>
                      <select
                        className="select select-sm w-full"
                        value={preset}
                        onChange={(e) => handlePresetChange(e.target.value)}
                      >
                        <option value="auto">{t.presetAuto}</option>
                        <option value="low">{t.presetLow}</option>
                        <option value="balanced">{t.presetBalanced}</option>
                        <option value="high">{t.presetHigh}</option>
                      </select>
                    </fieldset>
                  </div>

                  {isSubmitting && uploadPct > 0 && (
                    <progress
                      className="progress progress-info w-full"
                      value={uploadPct}
                      max="100"
                    />
                  )}

                  <button
                    type="submit"
                    className="btn btn-primary w-full"
                    disabled={isSubmitting}
                  >
                    <AudioLines className="w-4 h-4" />
                    {isSubmitting ? t.uploading : t.startIsolateBtn}
                  </button>
                </div>
              </form>

              <div className="lg:col-span-7 space-y-3">
                <div className="card bg-base-100 border border-base-300">
                  <div className="card-body p-4 space-y-3">
                    <div className="flex items-center justify-between">
                      <h2 className="card-title text-base">
                        {t.isolatedResultsTitle}
                        {isolatedJobs.length > 0 && (
                          <span className="badge badge-sm badge-ghost font-mono">{isolatedJobs.length}</span>
                        )}
                      </h2>
                    </div>
                    {isolatedJobs.length === 0 ? (
                      <div className="py-12 text-center text-sm text-base-content/60">
                        {t.noJobs}
                      </div>
                    ) : (
                      <div className="space-y-3">
                        {pagedIsolatedJobs.map((job) => {
                          const pct = Math.round((job.progress || 0) * 100);
                          const ready = Boolean(job.vocals_path && job.bgm_path);
                          return (
                            <div
                              key={job.id}
                              className="p-3 rounded-box border border-base-300 bg-base-200/40 space-y-2"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <div className="min-w-0">
                                  <div className="font-medium text-sm truncate">
                                    {job.filename}
                                  </div>
                                  <div className="flex items-center gap-2 mt-1 text-xs">
                                    <StatusBadge status={job.status} stage={job.stage} t={t} />
                                    <span className="badge badge-xs badge-soft">
                                      {job.demucs_model || "htdemucs"}
                                    </span>
                                    {job.duration_sec > 0 && (
                                      <span className="font-mono">
                                        {formatClock(job.duration_sec)}
                                      </span>
                                    )}
                                  </div>
                                </div>
                                <button
                                  type="button"
                                  className="btn btn-xs btn-ghost text-error"
                                  onClick={() => handleDelete(job.id)}
                                >
                                  <Trash2 className="w-3.5 h-3.5" />
                                </button>
                              </div>

                              {!ready && (
                                <progress
                                  className="progress progress-info w-full"
                                  value={pct}
                                  max="100"
                                />
                              )}

                              {ready && (
                                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                                  <div className="p-2.5 rounded-box bg-base-100 border border-base-300 space-y-1.5">
                                    <div className="flex items-center justify-between text-xs font-semibold">
                                      <span className="flex items-center gap-1">
                                        <Mic className="w-3.5 h-3.5 text-success" />
                                        {t.stemVocals}
                                      </span>
                                      <a
                                        href={`/api/jobs/${job.id}/stem/vocals?download=1`}
                                        className="btn btn-xs btn-outline"
                                      >
                                        <Download className="w-3 h-3" />
                                        WAV
                                      </a>
                                    </div>
                                    <audio
                                      controls
                                      preload="none"
                                      className="w-full h-8"
                                      src={`/api/jobs/${job.id}/stem/vocals`}
                                    />
                                  </div>
                                  <div className="p-2.5 rounded-box bg-base-100 border border-base-300 space-y-1.5">
                                    <div className="flex items-center justify-between text-xs font-semibold">
                                      <span className="flex items-center gap-1">
                                        <Music className="w-3.5 h-3.5 text-info" />
                                        {t.stemBgm}
                                      </span>
                                      <a
                                        href={`/api/jobs/${job.id}/stem/bgm?download=1`}
                                        className="btn btn-xs btn-outline"
                                      >
                                        <Download className="w-3 h-3" />
                                        WAV
                                      </a>
                                    </div>
                                    <audio
                                      controls
                                      preload="none"
                                      className="w-full h-8"
                                      src={`/api/jobs/${job.id}/stem/bgm`}
                                    />
                                  </div>
                                </div>
                              )}
                            </div>
                          );
                        })}
                        {totalIsolatedPages > 1 && (
                          <div className="flex items-center justify-between pt-2">
                            <span className="text-xs text-base-content/60 font-mono">
                              {safeIsolatedPage * ISOLATED_PAGE_SIZE + 1}–{Math.min((safeIsolatedPage + 1) * ISOLATED_PAGE_SIZE, isolatedJobs.length)} / {isolatedJobs.length}
                            </span>
                            <div className="join">
                              <button
                                type="button"
                                className="join-item btn btn-xs"
                                disabled={safeIsolatedPage === 0}
                                onClick={() => setIsolatedPage((p) => Math.max(0, p - 1))}
                              >
                                {t.pagePrev}
                              </button>
                              <span className="join-item btn btn-xs btn-ghost no-animation font-mono">
                                {safeIsolatedPage + 1} / {totalIsolatedPages}
                              </span>
                              <button
                                type="button"
                                className="join-item btn btn-xs"
                                disabled={safeIsolatedPage >= totalIsolatedPages - 1}
                                onClick={() => setIsolatedPage((p) => Math.min(totalIsolatedPages - 1, p + 1))}
                              >
                                {t.pageNext}
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* VIEW 5: PADDLEOCR CHINESE VIDEO HARDSUB EXTRACTOR */}
          {navView === "ocr" && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-start">
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  submitJob("ocr");
                }}
                className="lg:col-span-6 card bg-base-100 border border-base-300"
              >
                <div className="card-body p-4 space-y-3">
                  <div className="flex items-center gap-2">
                    <ScanText className="w-5 h-5 text-info" />
                    <h2 className="card-title text-base">{t.ocrTitle}</h2>
                  </div>
                  <p className="text-xs text-base-content/70">{t.ocrSubtitle}</p>

                  {renderSourceSelector()}

                  <div className="divider my-1" />

                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    <fieldset className="fieldset">
                      <legend className="fieldset-legend">{t.ocrProfileLabel}</legend>
                      <select
                        className="select select-sm w-full"
                        value={ocrProfile}
                        onChange={(e) => setOcrProfile(e.target.value)}
                      >
                        {OCR_PROFILES.map((p) => (
                          <option key={p.id} value={p.id}>
                            {p.label}
                          </option>
                        ))}
                      </select>
                    </fieldset>
                    <fieldset className="fieldset">
                      <legend className="fieldset-legend">{t.ocrLangLabel}</legend>
                      <select
                        className="select select-sm w-full"
                        value={ocrLang}
                        onChange={(e) => setOcrLang(e.target.value)}
                      >
                        {OCR_LANGUAGES.map((l) => (
                          <option key={l.code} value={l.code}>
                            {l.label}
                          </option>
                        ))}
                      </select>
                    </fieldset>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <fieldset className="fieldset">
                      <legend className="fieldset-legend">{t.ocrFpsLabel}</legend>
                      <select
                        className="select select-sm w-full"
                        value={ocrFps}
                        onChange={(e) => setOcrFps(Number(e.target.value))}
                      >
                        <option value={1}>1.0 FPS (Fastest)</option>
                        <option value={1.5}>1.5 FPS</option>
                        <option value={2}>2.0 FPS (Recommended)</option>
                        <option value={3}>3.0 FPS (Fast dialogue)</option>
                      </select>
                    </fieldset>
                    <fieldset className="fieldset">
                      <legend className="fieldset-legend">{t.ocrConfLabel}</legend>
                      <input
                        type="number"
                        step="0.05"
                        min="0.2"
                        max="0.95"
                        className="input input-sm w-full"
                        value={ocrConf}
                        onChange={(e) => setOcrConf(e.target.value)}
                      />
                    </fieldset>
                  </div>

                  {isSubmitting && uploadPct > 0 && (
                    <progress
                      className="progress progress-info w-full"
                      value={uploadPct}
                      max="100"
                    />
                  )}

                  <button
                    type="submit"
                    className="btn btn-primary w-full"
                    disabled={isSubmitting}
                  >
                    <ScanText className="w-4 h-4" />
                    {isSubmitting ? t.uploading : t.startOcrBtn}
                  </button>
                </div>
              </form>

              {/* Subtitle ROI Box Visual Configurator */}
              <div className="lg:col-span-6 card bg-base-100 border border-base-300">
                <div className="card-body p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="font-semibold text-sm">{t.ocrRoiTitle}</h3>
                    {inputTab === "local" && (
                      <div className="flex items-center gap-2">
                        <input
                          type="number"
                          min="0"
                          step="1"
                          className="input input-xs w-20 font-mono"
                          title={t.ocrPreviewTimeLabel}
                          value={ocrPreviewSec}
                          onChange={(e) => setOcrPreviewSec(e.target.value)}
                        />
                        <button
                          type="button"
                          className="btn btn-xs btn-outline"
                          disabled={ocrPreviewLoading}
                          onClick={loadOcrPreview}
                        >
                          {ocrPreviewLoading ? "..." : t.ocrPreviewBtn}
                        </button>
                      </div>
                    )}
                  </div>

                  <div className="relative bg-neutral rounded-box overflow-hidden flex items-center justify-center min-h-56 max-h-96">
                    {ocrPreviewUrl ? (
                      <div className="relative inline-block">
                        <img
                          src={ocrPreviewUrl}
                          alt="OCR frame preview"
                          className="max-h-96 w-auto block"
                        />
                        <div
                          className="absolute border-2 border-success bg-success/20 pointer-events-none"
                          style={{
                            top: `${ocrRoi.y1 * 100}%`,
                            height: `${Math.max(0.05, ocrRoi.y2 - ocrRoi.y1) * 100}%`,
                            left: `${ocrRoi.x1 * 100}%`,
                            width: `${Math.max(0.05, ocrRoi.x2 - ocrRoi.x1) * 100}%`,
                          }}
                        />
                      </div>
                    ) : (
                      <div className="relative w-full h-56 flex items-center justify-center text-xs text-neutral-content/60">
                        <span>{t.ocrPreviewBtn}</span>
                        <div
                          className="absolute border-2 border-dashed border-success bg-success/15 pointer-events-none"
                          style={{
                            top: `${ocrRoi.y1 * 100}%`,
                            height: `${Math.max(0.05, ocrRoi.y2 - ocrRoi.y1) * 100}%`,
                            left: `${ocrRoi.x1 * 100}%`,
                            width: `${Math.max(0.05, ocrRoi.x2 - ocrRoi.x1) * 100}%`,
                          }}
                        />
                      </div>
                    )}
                  </div>

                  <div className="grid grid-cols-2 gap-3 text-xs">
                    <label className="space-y-1">
                      <div className="flex justify-between">
                        <span>{t.ocrTop}</span>
                        <span className="font-mono">{Math.round(ocrRoi.y1 * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        min="0"
                        max="90"
                        value={Math.round(ocrRoi.y1 * 100)}
                        onChange={(e) => {
                          const v = Number(e.target.value) / 100;
                          setOcrRoi((r) => ({ ...r, y1: Math.min(v, r.y2 - 0.05) }));
                        }}
                        className="range range-xs range-success w-full"
                      />
                    </label>
                    <label className="space-y-1">
                      <div className="flex justify-between">
                        <span>{t.ocrBottom}</span>
                        <span className="font-mono">{Math.round(ocrRoi.y2 * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        min="10"
                        max="100"
                        value={Math.round(ocrRoi.y2 * 100)}
                        onChange={(e) => {
                          const v = Number(e.target.value) / 100;
                          setOcrRoi((r) => ({ ...r, y2: Math.max(v, r.y1 + 0.05) }));
                        }}
                        className="range range-xs range-success w-full"
                      />
                    </label>
                    <label className="space-y-1">
                      <div className="flex justify-between">
                        <span>{t.ocrLeft}</span>
                        <span className="font-mono">{Math.round(ocrRoi.x1 * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        min="0"
                        max="85"
                        value={Math.round(ocrRoi.x1 * 100)}
                        onChange={(e) => {
                          const v = Number(e.target.value) / 100;
                          setOcrRoi((r) => ({ ...r, x1: Math.min(v, r.x2 - 0.1) }));
                        }}
                        className="range range-xs w-full"
                      />
                    </label>
                    <label className="space-y-1">
                      <div className="flex justify-between">
                        <span>{t.ocrRight}</span>
                        <span className="font-mono">{Math.round(ocrRoi.x2 * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        min="15"
                        max="100"
                        value={Math.round(ocrRoi.x2 * 100)}
                        onChange={(e) => {
                          const v = Number(e.target.value) / 100;
                          setOcrRoi((r) => ({ ...r, x2: Math.max(v, r.x1 + 0.1) }));
                        }}
                        className="range range-xs w-full"
                      />
                    </label>
                  </div>
                </div>
              </div>
            </div>
          )}
        </main>
      </div>

      {/* Left Admin Sidebar (daisyUI drawer-side) */}
      <div className="drawer-side z-30">
        <label htmlFor="admin-drawer" aria-label="close sidebar" className="drawer-overlay" />
        <aside className="bg-base-100 border-r border-base-300 min-h-full w-68 flex flex-col">
          <div className="p-4 border-b border-base-300 flex items-center gap-2.5">
            <Sparkles className="w-6 h-6 text-primary shrink-0" />
            <div className="min-w-0">
              <div className="font-bold text-base leading-tight truncate">{t.appTitle}</div>
              <div className="text-xs text-base-content/60 truncate">Whisper + Demucs</div>
            </div>
          </div>

          <ul className="menu w-full grow p-3 gap-1">
            <li className="menu-title">{t.navMain}</li>
            <li>
              <button
                type="button"
                className={navView === "overview" ? "menu-active" : ""}
                onClick={() => setNavView("overview")}
              >
                <LayoutDashboard className="w-4 h-4" />
                {t.navOverview}
              </button>
            </li>
            <li>
              <button
                type="button"
                className={navView === "create" ? "menu-active" : ""}
                onClick={() => setNavView("create")}
              >
                <PlusCircle className="w-4 h-4" />
                {t.navCreate}
              </button>
            </li>
            <li>
              <button
                type="button"
                className={navView === "studio" ? "menu-active" : ""}
                onClick={() => setNavView("studio")}
              >
                <FileAudio className="w-4 h-4" />
                {t.navStudio}
              </button>
            </li>
            <li>
              <button
                type="button"
                className={navView === "isolator" ? "menu-active" : ""}
                onClick={() => setNavView("isolator")}
              >
                <AudioLines className="w-4 h-4" />
                {t.navIsolator}
              </button>
            </li>
            <li>
              <button
                type="button"
                className={navView === "ocr" ? "menu-active" : ""}
                onClick={() => setNavView("ocr")}
              >
                <ScanText className="w-4 h-4" />
                {t.navOcr}
              </button>
            </li>
          </ul>

          {hw && (
            <div className="p-3 border-t border-base-300 text-xs space-y-1 text-base-content/70">
              <div className="font-semibold text-base-content">{t.navEngine}</div>
              <div>
                {hw.has_cuda ? `CUDA: ${hw.gpu_name}` : `CPU: ${hw.physical_cores}C • ${hw.total_ram_gb}GB`}
              </div>
              <div>Tier: {hw.recommended_tier.toUpperCase()} • Zero-Drop</div>
            </div>
          )}
        </aside>
      </div>

      {/* Local Folder / Video Browser Modal */}
      <dialog ref={browseModalRef} className="modal">
        <div className="modal-box max-w-2xl space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="font-bold text-base">{t.browseModalTitle}</h3>
            <form method="dialog">
              <button className="btn btn-xs btn-ghost">{t.closeBtn}</button>
            </form>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              className="btn btn-xs"
              disabled={!browseData.current || browseLoading}
              onClick={() => loadBrowseDir(browseData.parent || "")}
            >
              <ArrowUp className="w-3.5 h-3.5" />
              {t.upFolder}
            </button>
            <input
              type="text"
              readOnly
              className="input input-xs w-full font-mono"
              value={browseData.current || "Drives & Shortcuts"}
            />
            {browseData.current && (
              <button
                type="button"
                className="btn btn-xs btn-success shrink-0"
                onClick={() => {
                  setLocalPath(browseData.current);
                  browseModalRef.current?.close();
                }}
              >
                {t.selectThisFolder}
              </button>
            )}
          </div>

          <div className="max-h-80 overflow-y-auto border border-base-300 rounded-box divide-y divide-base-300">
            {browseData.dirs.map((d) => (
              <button
                key={d.path}
                type="button"
                className="w-full text-left px-3 py-2 hover:bg-base-200 flex items-center gap-2 text-sm"
                onClick={() => loadBrowseDir(d.path)}
              >
                <Folder className="w-4 h-4 text-warning shrink-0" />
                <span className="truncate">{d.name}</span>
              </button>
            ))}
            {browseData.files.map((f) => (
              <button
                key={f.path}
                type="button"
                className="w-full text-left px-3 py-2 hover:bg-base-200 flex items-center justify-between gap-2 text-sm"
                onClick={() => {
                  setLocalPath(f.path);
                  browseModalRef.current?.close();
                }}
              >
                <span className="flex items-center gap-2 min-w-0">
                  <FileAudio className="w-4 h-4 text-info shrink-0" />
                  <span className="truncate">{f.name}</span>
                </span>
                <span className="text-xs text-base-content/50 shrink-0">
                  {(f.size_bytes / (1024 * 1024)).toFixed(1)} MB
                </span>
              </button>
            ))}
          </div>
        </div>
        <form method="dialog" className="modal-backdrop">
          <button>close</button>
        </form>
      </dialog>
    </div>
  );
}
