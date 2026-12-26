"use client";

import React, { useMemo, useState } from "react";
import {
  AudioWaveform,
  Award,
  CheckCircle2,
  Cpu,
  Download,
  Globe,
  Layers,
  Lock,
  Mic,
  Moon,
  Play,
  SlidersHorizontal,
  Sparkles,
  Sun,
  Terminal,
  Upload,
} from "lucide-react";

type SectionTab = "daw" | "train" | "alphabet" | "arch";

const PERSIAN_VOCAB = [
  { id: 0, tok: "<pad>" }, { id: 1, tok: "<s>" }, { id: 2, tok: "</s>" }, { id: 3, tok: "<unk>" }, { id: 4, tok: "|" },
  { id: 5, tok: "آ" }, { id: 6, tok: "ئ" }, { id: 7, tok: "ا" }, { id: 8, tok: "ب" }, { id: 9, tok: "ت" },
  { id: 10, tok: "ث" }, { id: 11, tok: "ج" }, { id: 12, tok: "ح" }, { id: 13, tok: "خ" }, { id: 14, tok: "د" },
  { id: 15, tok: "ذ" }, { id: 16, tok: "ر" }, { id: 17, tok: "ز" }, { id: 18, tok: "س" }, { id: 19, tok: "ش" },
  { id: 20, tok: "ص" }, { id: 21, tok: "ض" }, { id: 22, tok: "ط" }, { id: 23, tok: "ظ" }, { id: 24, tok: "ع" },
  { id: 25, tok: "غ" }, { id: 26, tok: "ف" }, { id: 27, tok: "ق" }, { id: 28, tok: "ل" }, { id: 29, tok: "م" },
  { id: 30, tok: "ن" }, { id: 31, tok: "ه" }, { id: 32, tok: "و" }, { id: 33, tok: "پ" }, { id: 34, tok: "چ" },
  { id: 35, tok: "ژ" }, { id: 36, tok: "ک" }, { id: 37, tok: "گ" }, { id: 38, tok: "ی" }, { id: 39, tok: "ZWNJ" },
];

const INITIAL_SEGMENTS = [
  { id: 1, start: "00:00:00,000", end: "00:00:08,400", conf: 96.4, speaker: "دبیرخانه شورا", text: "به نام خدا؛ جلسه رسمی شورای عالی آموزش و پرورش درباره تدوین بودجه هنرستان‌های فنی‌وحرفه‌ای آغاز می‌شود." },
  { id: 2, start: "00:00:08,400", end: "00:00:17,200", conf: 94.8, speaker: "کارگروه تخصصی", text: "سامانه بومی نگاره با اجرای کاملاً محلی و بدون ارسال هیچ داده‌ای به فضای ابری، صوت جلسات را به متن دقیق فارسی تبدیل می‌کند." },
  { id: 3, start: "00:00:17,200", end: "00:00:25,900", conf: 95.6, speaker: "عضو شورا", text: "گزارش عملکرد مدارس خارج از کشور و بازآموزی مدل صوتی با داده‌های تخصصی آموزش و پرورش در دستور کار قرار گرفت." },
];

const WAVE_BARS = [
  18, 34, 58, 82, 74, 92, 66, 84, 52, 36, 10, 8, 28, 62, 88, 96, 78, 84, 90, 64, 48, 12, 9,
  40, 72, 94, 76, 86, 68, 54, 78, 90, 62, 44, 24, 58, 80, 68, 42, 18,
];

const API_BASE = process.env.NEXT_PUBLIC_NEGAREH_API ?? "http://localhost:8090";

export default function NegarehEditorialStudio() {
  const [lang, setLang] = useState<"fa" | "en">("fa");
  const [dark, setDark] = useState(false);
  const [tab, setTab] = useState<SectionTab>("daw");
  const [activeSeg, setActiveSeg] = useState(1);
  const [fmt, setFmt] = useState<"srt" | "vtt" | "txt" | "json">("srt");
  const [segments, setSegments] = useState(INITIAL_SEGMENTS);
  const [statusNote, setStatusNote] = useState("");

  // Training Workbench
  const [epochs, setEpochs] = useState(30);
  const [batchSize, setBatchSize] = useState(4);
  const [gradAccum, setGradAccum] = useState(4);
  const [lr, setLr] = useState("1e-4");
  const [freezeCnn, setFreezeCnn] = useState(true);
  const [resumePth, setResumePth] = useState("Fine Tuning File/model_epoch_135.pth");

  // Normalizer Lab
  const [rawSample, setRawSample] = useState("سلام! كشور ایران در سال ۱۳۹۹، نخستین مدل بومي و آفلاین نگاره را برای شورای عالی آموزش و پرورش ساخت.");

  const isFa = lang === "fa";

  const normSample = useMemo(
    () =>
      rawSample
        .replace(/ك/g, "ک")
        .replace(/[يیى]/g, "ی")
        .replace(/[ةۀ]/g, "ه")
        .replace(/[أإٱ]/g, "ا")
        .replace(/[\u064b-\u065f]/g, "")
        .replace(/[.,!?;:«»"'()[\]{}\-–—؟،؛…]+/g, " ")
        .replace(/\s+/g, " ")
        .trim(),
    [rawSample]
  );

  const exportPreview = useMemo(() => {
    if (fmt === "txt") return segments.map((s) => s.text).join("\n");
    if (fmt === "vtt") return "WEBVTT\n\n" + segments.map((s) => `${s.start.replace(",", ".")} --> ${s.end.replace(",", ".")}\n${s.text}`).join("\n\n");
    if (fmt === "json") return JSON.stringify({ engine: "Negareh Persian ASR v2.0", offline: true, segments }, null, 2);
    return segments.map((s) => `${s.id}\n${s.start} --> ${s.end}\n${s.text}`).join("\n\n");
  }, [fmt, segments]);

  const cliRecipe = useMemo(() => {
    return `# 1. Silence-aware segmentation of council videos into 8–20s 16kHz WAVs
negareh prepare --media-dir ./raw_council_videos --out ./dataset/wav_chunks

# 2. Persian text normalization, 40-token OOV audit & train/val/test split
negareh prepare --manifest ./dataset/manifest.csv --out ./dataset/splits

# 3. Wav2Vec2-CTC fine-tuning (AMP FP16 · Cosine LR · Best-WER Checkpointing)
negareh train \\
  --train-manifest ./dataset/splits/train.csv \\
  --val-manifest ./dataset/splits/val.csv \\
  --epochs ${epochs} --batch-size ${batchSize} --grad-accum ${gradAccum} --lr ${lr}${resumePth ? ` \\\n  --resume "${resumePth}"` : ""}${freezeCnn ? "" : " \\\n  --no-freeze-cnn"} \\
  --out ./checkpoints/negareh-v2

# 4. Evaluate WER/CER & export ONNX / INT8 CPU weights
negareh eval --manifest ./dataset/splits/test.csv --checkpoint ./checkpoints/negareh-v2/best_model.pth
negareh export --checkpoint ./checkpoints/negareh-v2/best_model.pth --format onnx --out ./exports/negareh.onnx`;
  }, [epochs, batchSize, gradAccum, lr, freezeCnn, resumePth]);

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    setStatusNote(isFa ? `در حال پیاده‌سازی آفلاین فایل «${f.name}»...` : `Transcribing '${f.name}' locally...`);
    try {
      const fd = new FormData();
      fd.append("file", f);
      const res = await fetch(`${API_BASE}/api/transcribe?fmt=json`, { method: "POST", body: fd });
      if (!res.ok) throw new Error();
      const data = await res.json();
      if (Array.isArray(data.segments) && data.segments.length) {
        setSegments(
          data.segments.map((s: { index: number; start_s: number; end_s: number; text: string; confidence: number }) => ({
            id: s.index,
            start: `00:00:${String(Math.floor(s.start_s)).padStart(2, "0")},000`,
            end: `00:00:${String(Math.floor(s.end_s)).padStart(2, "0")},000`,
            conf: Number((s.confidence * 100).toFixed(1)),
            speaker: "Local Audio",
            text: s.text,
          }))
        );
      }
      setStatusNote(`✔ ${f.name} · RTF ${data.rtf} · ${data.device}`);
    } catch {
      setStatusNote(isFa ? "حالت پیش‌نمایش — برای پردازش زنده، دستور `negareh serve` را روی سیستم محلی اجرا کنید." : "Preview mode — run `negareh serve` locally with your Model/ weights.");
    }
  };

  const handleDownload = () => {
    const blob = new Blob([exportPreview], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `negareh_session.${fmt}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // Theme tokens (Editorial Ivory Daylight vs Midnight Lapis)
  const cardCls = dark
    ? "bg-[#0F1B35]/90 border border-teal-400/20 text-slate-100 shadow-xl shadow-black/30"
    : "bg-white border border-stone-200/90 text-[#131C31] shadow-sm shadow-stone-900/5";
  const mutedCls = dark ? "text-slate-400" : "text-stone-500";
  const subPanelCls = dark ? "bg-[#081226] border border-slate-800" : "bg-[#FAF7F0] border border-stone-200";

  return (
    <div dir={isFa ? "rtl" : "ltr"} className={`min-h-screen flex flex-col transition-colors ${dark ? "night-lapis-bg text-slate-100" : "editorial-bg text-[#131C31]"}`}>
      {/* SOVEREIGN ARCHITECTURAL MASTHEAD */}
      <header className={`sticky top-0 z-40 border-b backdrop-blur-md ${dark ? "bg-[#081226]/90 border-slate-800" : "bg-[#FAF7F0]/90 border-stone-200"}`}>
        <div className="max-w-7xl mx-auto px-6 h-16 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3.5">
            <img src="/logo.png" alt="Negareh Emblem" className="w-10 h-10 rounded-xl border border-amber-600/40 shadow-sm" />
            <div>
              <div className="flex items-center gap-2">
                <span className="font-black text-lg tracking-tight">{isFa ? "نگاره" : "NEGAREH"}</span>
                <span dir="ltr" className={`mono text-[10px] font-bold px-2 py-0.5 rounded-full border ${dark ? "bg-amber-500/15 border-amber-400/40 text-amber-300" : "bg-amber-50 border-amber-300 text-amber-800"}`}>
                  EST. 1399 SH · IRAN
                </span>
              </div>
              <p className={`text-[11px] ${mutedCls}`}>
                {isFa ? "شورای عالی آموزش و پرورش ایران · نخستین مدل بومی صوت به متن فارسی" : "Supreme Council of Education of Iran · First Indigenous Local Persian ASR"}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <span dir="ltr" className={`hidden md:inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs mono font-semibold border ${dark ? "bg-teal-500/10 border-teal-400/30 text-teal-300" : "bg-teal-50 border-teal-200 text-teal-800"}`}>
              <Lock className="w-3.5 h-3.5" /> 100% AIR-GAPPED LOCAL
            </span>
            <button
              onClick={() => setDark(!dark)}
              title="Toggle Editorial Daylight / Midnight Lapis"
              className={`p-2 rounded-xl border transition cursor-pointer ${dark ? "bg-slate-900 border-slate-700 text-amber-300" : "bg-white border-stone-200 text-[#0F1E3D] hover:bg-stone-50"}`}
            >
              {dark ? <Sun className="w-4 h-4" /> : <Moon className="w-4 h-4" />}
            </button>
            <button
              onClick={() => setLang(isFa ? "en" : "fa")}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-xl border text-xs font-bold transition cursor-pointer ${dark ? "bg-amber-500/15 border-amber-400/40 text-amber-200" : "bg-[#0F1E3D] border-[#0F1E3D] text-amber-200 hover:bg-[#162952]"}`}
            >
              <Globe className="w-3.5 h-3.5" />
              <span>{isFa ? "English" : "فارسی"}</span>
            </button>
          </div>
        </div>
      </header>

      <main className="max-w-7xl w-full mx-auto px-6 py-7 flex-1 space-y-6">
        {/* EDITORIAL HERO BENTO — COMPLETELY DISTINCT FROM MODCRAFT */}
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          <div className={`lg:col-span-8 rounded-3xl p-7 relative overflow-hidden ${dark ? "bg-gradient-to-br from-[#0F1E3D] to-[#0B152C] border border-amber-400/30" : "bg-[#0F1E3D] text-white shadow-xl shadow-[#0F1E3D]/15"}`}>
            <div className="absolute -top-16 -end-16 w-64 h-64 rounded-full bg-teal-400/15 blur-3xl pointer-events-none" />
            <div className="absolute -bottom-16 -start-12 w-56 h-56 rounded-full bg-amber-400/15 blur-3xl pointer-events-none" />
            <div className="relative space-y-3">
              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-amber-400/15 border border-amber-300/40 text-amber-200 text-xs font-bold">
                <Award className="w-3.5 h-3.5" />
                <span>
                  {isFa
                    ? "به سفارش شورای عالی آموزش و پرورش ایران · سال ۱۳۹۹ خورشیدی"
                    : "Commissioned by the Supreme Council of Education of Iran · Est. 1399 SH"}
                </span>
              </div>
              <h1 className="text-2xl md:text-4xl font-black tracking-tight text-white leading-tight">
                {isFa
                  ? "نگاره — نخستین مدل بومی ایرانی تبدیل صوت به متن فارسی به‌صورت لوکال"
                  : "Negareh — Iran's First Indigenous Local Persian Speech-to-Text AI"}
              </h1>
              <p className="text-sm text-slate-200/90 leading-relaxed max-w-2xl">
                {isFa
                  ? "استودیوی تخصصی پیاده‌سازی آفلاین جلسات، ابزار خط فرمان (CLI) جامع استفاده و بازآموزی Wav2Vec2-XLSR-53، با الفبای اختصاصی ۴۰ توکنی فارسی و حفظ کامل نیم‌فاصله."
                  : "Sovereign offline Persian ASR workstation combining a 315M Wav2Vec2-XLSR-53 CTC backbone, silence-aware long-form segmentation, full training CLI, and ONNX/INT8 local CPU export."}
              </p>
            </div>
          </div>

          {/* Right Sovereign Telemetry Bento 2x2 */}
          <div className="lg:col-span-4 grid grid-cols-2 gap-3.5">
            {[
              { v: "1399 SH", k: isFa ? "سال تأسیس ملی" : "National Pioneer", accent: "text-amber-600 dark:text-amber-300" },
              { v: "315M CTC", k: isFa ? "معماری XLSR-53" : "XLSR-53 Params", accent: "text-teal-700 dark:text-teal-300" },
              { v: "40 Tokens", k: isFa ? "الفبای + نیم‌فاصله" : "Persian + ZWNJ", accent: "text-[#0F1E3D] dark:text-sky-300" },
              { v: "0 Bytes", k: isFa ? "ارسال به ابر (آفلاین)" : "Cloud Telemetry", accent: "text-emerald-700 dark:text-emerald-300" },
            ].map((stat) => (
              <div key={stat.v} className={`rounded-2xl p-4 flex flex-col justify-between ${cardCls}`}>
                <div dir="ltr" className={`mono text-xl font-black ${dark ? "text-teal-300" : stat.accent}`}>{stat.v}</div>
                <div className={`text-xs font-semibold ${mutedCls}`}>{stat.k}</div>
              </div>
            ))}
          </div>
        </section>

        {/* PILL SEGMENTED NAVIGATION */}
        <nav className={`inline-flex flex-wrap gap-1.5 p-1.5 rounded-2xl border ${dark ? "bg-[#0F1B35] border-slate-800" : "bg-white border-stone-200 shadow-xs"}`}>
          {([
            { id: "daw", icon: AudioWaveform, fa: "استودیو صوت و زیرنویس", en: "Pro-Audio & Transcript DAW" },
            { id: "train", icon: SlidersHorizontal, fa: "خط لوله آموزش CLI", en: "Training & CLI Workbench" },
            { id: "alphabet", icon: Sparkles, fa: "الفبای ۴۰ توکنی و نیم‌فاصله", en: "40-Token Persian Lab" },
            { id: "arch", icon: Cpu, fa: "معماری شبکه عصبی", en: "Neural Architecture" },
          ] as const).map((item) => {
            const Icon = item.icon;
            const active = tab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setTab(item.id)}
                className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-bold transition cursor-pointer ${
                  active
                    ? dark
                      ? "bg-teal-400 text-slate-950"
                      : "bg-[#0F1E3D] text-white shadow-sm"
                    : `${mutedCls} hover:opacity-80`
                }`}
              >
                <Icon className="w-4 h-4" />
                <span>{isFa ? item.fa : item.en}</span>
              </button>
            );
          })}
        </nav>

        {/* TAB 1: PRO-AUDIO DAW TIMELINE + TRANSCRIPT STUDIO */}
        {tab === "daw" && (
          <div className="space-y-5">
            {/* DAW Multi-Segment Acoustic Timeline */}
            <div className={`rounded-3xl p-6 space-y-4 ${cardCls}`}>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2.5">
                  <div className={`w-9 h-9 rounded-xl flex items-center justify-center ${dark ? "bg-teal-500/20 text-teal-300" : "bg-teal-50 text-teal-700"}`}>
                    <AudioWaveform className="w-5 h-5" />
                  </div>
                  <div>
                    <div className="text-sm font-bold">{isFa ? "نوار صوتی هوشمند با تشخیص خودکار سکوت (-38 dBFS)" : "Silence-Aware Acoustic DAW Timeline (-38 dBFS)"}</div>
                    <div dir="ltr" className={`mono text-[11px] ${mutedCls}`}>16,000 Hz Mono PCM → 320× CNN Downsample → 50 Hz CTC Frames</div>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <label className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-bold cursor-pointer border transition ${dark ? "bg-slate-900 border-teal-400/40 text-teal-200 hover:bg-slate-800" : "bg-[#FAF7F0] border-stone-300 text-[#0F1E3D] hover:bg-stone-100"}`}>
                    <Upload className="w-3.5 h-3.5" />
                    <span>{isFa ? "بارگذاری صوت / ویدیو محلی" : "Load Local Audio / Video"}</span>
                    <input type="file" accept="audio/*,video/*" onChange={handleUpload} className="hidden" />
                  </label>
                  <span dir="ltr" className={`hidden sm:inline-flex items-center gap-1.5 px-3 py-2 rounded-xl mono text-xs ${subPanelCls}`}>
                    <Mic className="w-3.5 h-3.5 text-teal-600" /> negareh live
                  </span>
                </div>
              </div>

              {statusNote && (
                <div className={`text-xs mono px-3.5 py-2 rounded-xl ${dark ? "bg-amber-500/15 text-amber-200" : "bg-amber-50 border border-amber-200 text-amber-900"}`}>
                  {statusNote}
                </div>
              )}

              {/* DAW Waveform Envelope */}
              <div className={`rounded-2xl p-4 space-y-2 ${subPanelCls}`}>
                <div className="h-20 flex items-end gap-1.5" dir="ltr">
                  {WAVE_BARS.map((h, idx) => {
                    const isSilence = h < 15;
                    const segIdx = idx < 12 ? 1 : idx < 23 ? 2 : 3;
                    const highlighted = segIdx === activeSeg;
                    return (
                      <button
                        key={idx}
                        onClick={() => setActiveSeg(segIdx)}
                        style={{ height: `${h}%` }}
                        className={`flex-1 rounded-full transition-all cursor-pointer ${
                          isSilence
                            ? "bg-amber-500/70"
                            : highlighted
                            ? "bg-teal-600 dark:bg-teal-400"
                            : dark
                            ? "bg-slate-700 hover:bg-slate-500"
                            : "bg-stone-300 hover:bg-stone-400"
                        }`}
                      />
                    );
                  })}
                </div>
                <div dir="ltr" className="grid grid-cols-3 text-[11px] mono pt-1">
                  <span className={activeSeg === 1 ? "text-teal-700 dark:text-teal-300 font-bold" : mutedCls}>● SEG 01 · 00:00 → 00:08.4</span>
                  <span className={activeSeg === 2 ? "text-teal-700 dark:text-teal-300 font-bold text-center" : `${mutedCls} text-center`}>● SEG 02 · 00:08.4 → 00:17.2</span>
                  <span className={activeSeg === 3 ? "text-teal-700 dark:text-teal-300 font-bold text-right" : `${mutedCls} text-right`}>● SEG 03 · 00:17.2 → 00:25.9</span>
                </div>
              </div>
            </div>

            {/* Split Pane: Editable Council Minutes + Export Preview */}
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
              <div className={`lg:col-span-7 rounded-3xl p-6 space-y-3 ${cardCls}`}>
                <div className="flex items-center justify-between pb-2 border-b border-stone-200/70 dark:border-slate-800">
                  <span className="text-sm font-extrabold flex items-center gap-2">
                    <Play className="w-4 h-4 text-teal-600" />
                    {isFa ? "صورتجلسه زمان‌بندی‌شده (خروجی مدل نگاره)" : "Timestamped Persian Transcript"}
                  </span>
                  <span dir="ltr" className={`mono text-xs ${mutedCls}`}>RTF 0.14 · OFFLINE</span>
                </div>
                {segments.map((s) => (
                  <div
                    key={s.id}
                    onClick={() => setActiveSeg(s.id)}
                    className={`rounded-2xl p-4 border transition cursor-pointer space-y-2 ${
                      activeSeg === s.id
                        ? dark
                          ? "bg-teal-500/10 border-teal-400/50"
                          : "bg-teal-50/70 border-teal-500/50"
                        : subPanelCls
                    }`}
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-bold text-amber-700 dark:text-amber-300">{s.speaker}</span>
                      <div dir="ltr" className="flex items-center gap-3 mono text-[11px]">
                        <span className={mutedCls}>{s.start} → {s.end}</span>
                        <span className="font-bold text-teal-700 dark:text-teal-300">{s.conf}%</span>
                      </div>
                    </div>
                    <p dir="rtl" className="text-sm leading-7 font-medium">{s.text}</p>
                  </div>
                ))}
              </div>

              <div className={`lg:col-span-5 rounded-3xl p-6 flex flex-col space-y-4 ${cardCls}`}>
                <div className="flex items-center justify-between">
                  <span className="text-sm font-extrabold">{isFa ? "خروجی استاندارد زیرنویس و متن" : "Subtitle & Document Export"}</span>
                  <button
                    onClick={handleDownload}
                    className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-teal-600 hover:bg-teal-700 text-white text-xs font-bold cursor-pointer"
                  >
                    <Download className="w-3.5 h-3.5" /> {isFa ? "دانلود" : "Export"}
                  </button>
                </div>
                <div className="flex gap-1.5" dir="ltr">
                  {(["srt", "vtt", "txt", "json"] as const).map((k) => (
                    <button
                      key={k}
                      onClick={() => setFmt(k)}
                      className={`flex-1 py-1.5 rounded-lg mono text-xs font-bold uppercase border cursor-pointer ${
                        fmt === k
                          ? "bg-[#0F1E3D] text-amber-200 border-[#0F1E3D]"
                          : `${subPanelCls} ${mutedCls}`
                      }`}
                    >
                      {k}
                    </button>
                  ))}
                </div>
                <pre dir="ltr" className="flex-1 rounded-2xl bg-[#0B1426] text-teal-200 mono text-xs leading-6 p-4 overflow-auto max-h-72">
                  <code>{exportPreview}</code>
                </pre>
              </div>
            </div>
          </div>
        )}

        {/* TAB 2: TRAINING & CLI WORKBENCH */}
        {tab === "train" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
            <div className={`lg:col-span-5 rounded-3xl p-6 space-y-4 ${cardCls}`}>
              <div className="text-sm font-extrabold flex items-center gap-2">
                <SlidersHorizontal className="w-4 h-4 text-amber-600" />
                <span>{isFa ? "پیکربندی آموزش و بازآموزی Wav2Vec2-CTC" : "Wav2Vec2-CTC Fine-Tuning Configurator"}</span>
              </div>
              <div className="grid grid-cols-2 gap-3" dir="ltr">
                <div>
                  <label className={`text-[11px] mono block mb-1 ${mutedCls}`}>Epochs</label>
                  <input type="number" value={epochs} onChange={(e) => setEpochs(Number(e.target.value) || 1)} className={`w-full rounded-xl px-3 py-2 mono text-sm ${subPanelCls}`} />
                </div>
                <div>
                  <label className={`text-[11px] mono block mb-1 ${mutedCls}`}>Learning Rate</label>
                  <input value={lr} onChange={(e) => setLr(e.target.value)} className={`w-full rounded-xl px-3 py-2 mono text-sm ${subPanelCls}`} />
                </div>
                <div>
                  <label className={`text-[11px] mono block mb-1 ${mutedCls}`}>Batch Size</label>
                  <input type="number" value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value) || 1)} className={`w-full rounded-xl px-3 py-2 mono text-sm ${subPanelCls}`} />
                </div>
                <div>
                  <label className={`text-[11px] mono block mb-1 ${mutedCls}`}>Grad Accum</label>
                  <input type="number" value={gradAccum} onChange={(e) => setGradAccum(Number(e.target.value) || 1)} className={`w-full rounded-xl px-3 py-2 mono text-sm ${subPanelCls}`} />
                </div>
              </div>
              <div dir="ltr">
                <label className={`text-[11px] mono block mb-1 ${mutedCls}`}>Resume Checkpoint (.pth)</label>
                <input value={resumePth} onChange={(e) => setResumePth(e.target.value)} className={`w-full rounded-xl px-3 py-2 mono text-xs ${subPanelCls}`} />
              </div>
              <label className="flex items-center gap-2 text-xs font-semibold cursor-pointer">
                <input type="checkbox" checked={freezeCnn} onChange={(e) => setFreezeCnn(e.target.checked)} className="accent-teal-600" />
                <span>Freeze 7-Layer CNN Feature Encoder (Recommended for Persian domain adaptation)</span>
              </label>
              <div dir="ltr" className={`rounded-2xl p-3.5 mono text-xs font-semibold flex items-center gap-2 ${dark ? "bg-teal-500/10 text-teal-300" : "bg-teal-50 text-teal-900 border border-teal-200"}`}>
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>Effective Batch = {batchSize * gradAccum} · AMP FP16 · Best-WER Checkpoint</span>
              </div>
            </div>

            <div className={`lg:col-span-7 rounded-3xl p-6 flex flex-col space-y-3 ${cardCls}`}>
              <div className="text-sm font-extrabold flex items-center gap-2">
                <Terminal className="w-4 h-4 text-teal-600" />
                <span>{isFa ? "خط لوله کامل دستورات CLI آموزش و استنتاج نگاره" : "End-to-End Negareh CLI Pipeline"}</span>
              </div>
              <pre dir="ltr" className="flex-1 rounded-2xl bg-[#0B1426] text-teal-200 mono text-xs leading-6 p-5 overflow-auto">
                <code>{cliRecipe}</code>
              </pre>
            </div>
          </div>
        )}

        {/* TAB 3: 40-TOKEN PERSIAN VOCAB LAB */}
        {tab === "alphabet" && (
          <div className="space-y-5">
            <div className={`rounded-3xl p-6 space-y-4 ${cardCls}`}>
              <div className="text-sm font-extrabold">{isFa ? "آزمایشگاه نرمال‌سازی متن و الفبای ۴۰ توکنی فارسی" : "Persian Acoustic Normalizer & 40-Token CTC Alphabet"}</div>
              <textarea dir="rtl" rows={2} value={rawSample} onChange={(e) => setRawSample(e.target.value)} className={`w-full rounded-2xl p-3.5 text-sm outline-none ${subPanelCls}`} />
              <div className={`rounded-2xl p-4 ${dark ? "bg-teal-500/10 border border-teal-400/30" : "bg-teal-50 border border-teal-200"}`}>
                <div dir="ltr" className="mono text-[10px] font-bold text-teal-700 dark:text-teal-300 mb-1">NORMALIZED PERSIAN CTC TARGET (ZWNJ PRESERVED)</div>
                <div dir="rtl" className="text-sm font-bold">{normSample}</div>
              </div>
              <div className="grid grid-cols-5 sm:grid-cols-8 md:grid-cols-10 gap-2" dir="ltr">
                {PERSIAN_VOCAB.map((v) => (
                  <div key={v.id} className={`rounded-xl p-2 text-center ${subPanelCls}`}>
                    <div className="text-base font-black">{v.tok}</div>
                    <div className="mono text-[10px] text-teal-700 dark:text-teal-300">#{v.id}</div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* TAB 4: ARCHITECTURE */}
        {tab === "arch" && (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            {[
              { tag: "STAGE 01", title: "7-Layer 1D CNN Encoder", body: "16 kHz Mono PCM · 512 channels · Kernels [10,3,3,3,3,2,2] · Strides [5,2,2,2,2,2,2] · 320× downsample → 50 Hz acoustic frames." },
              { tag: "STAGE 02", title: "24-Layer Transformer (XLSR-53)", body: "Hidden 1024 · 16 attention heads · 4096 FFN · GELU · Stable LayerNorm · LayerDrop 0.1 · ~315M parameters fine-tuned across 135+ epochs." },
              { tag: "STAGE 03", title: "40-Token Persian CTC Head", body: "Tailored 34 Persian letters + ZWNJ (نیم‌فاصله) + word delimiter '|'. Zero cloud dependency + ONNX & Dynamic INT8 CPU export." },
            ].map((c) => (
              <div key={c.tag} className={`rounded-3xl p-6 space-y-2.5 ${cardCls}`}>
                <div dir="ltr" className="mono text-xs font-bold text-amber-600 dark:text-amber-300 flex items-center gap-1.5">
                  <Layers className="w-4 h-4" /> {c.tag}
                </div>
                <h3 className="text-lg font-black">{c.title}</h3>
                <p className={`text-xs leading-relaxed ${mutedCls}`}>{c.body}</p>
              </div>
            ))}
          </div>
        )}
      </main>

      <footer className={`border-t py-4 text-center text-xs ${dark ? "border-slate-800 text-slate-400" : "border-stone-200 text-stone-500"}`}>
        نگاره (Negareh) · تأسیس ۱۳۹۹ خورشیدی به سفارش شورای عالی آموزش و پرورش ایران · طراحی و پیاده‌سازی توسط{" "}
        <span className="font-bold text-teal-700 dark:text-teal-300">عرشیا سیدجلیلی (ArshiaAi)</span>
      </footer>
    </div>
  );
}
