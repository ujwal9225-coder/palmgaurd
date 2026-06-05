import { useState, useRef } from "react"

export default function App() {
  const [file, setFile] = useState(null)
  const [mode, setMode] = useState("blur")
  const [status, setStatus] = useState("idle")
  const [progress, setProgress] = useState(0)
  const [outputUrl, setOutputUrl] = useState(null)
  const [error, setError] = useState(null)
  const [dragOver, setDragOver] = useState(false)
  const inputRef = useRef()

  const handleFile = (f) => {
    if (!f) return
    setFile(f)
    setOutputUrl(null)
    setError(null)
    setStatus("idle")
  }

  const handleDrop = (e) => {
    e.preventDefault()
    setDragOver(false)
    handleFile(e.dataTransfer.files[0])
  }

  const handleProcess = async () => {
    if (!file) return
    setStatus("processing")
    setProgress(10)
    setError(null)
    setOutputUrl(null)

    const interval = setInterval(() => {
      setProgress((p) => Math.min(p + 2, 90))
    }, 1000)

    try {
      const formData = new FormData()
      formData.append("file", file)

      const res = await fetch(
        "http://localhost:8000/process?mode=" + mode,
        { method: "POST", body: formData }
      )

      clearInterval(interval)

      if (!res.ok) {
        const err = await res.json()
        throw new Error(err.detail || "Processing failed")
      }

      const blob = await res.blob()
      setOutputUrl(URL.createObjectURL(blob))
      setProgress(100)
      setStatus("done")

    } catch (err) {
      clearInterval(interval)
      setError(err.message)
      setStatus("error")
      setProgress(0)
    }
  }

  const handleReset = () => {
    setFile(null)
    setOutputUrl(null)
    setError(null)
    setStatus("idle")
    setProgress(0)
  }

  const modes = ["blur", "skin", "pixelate"]
  const icons = { blur: "🌫️", skin: "🖐️", pixelate: "🔲" }
  const descs = { blur: "Gaussian blur", skin: "Fake skin texture", pixelate: "Pixel blocks" }

  const S = {
    page: { minHeight:"100vh", background:"#0a0a0f", color:"white", display:"flex", flexDirection:"column", alignItems:"center", padding:"48px 16px", fontFamily:"sans-serif" },
    wrap: { width:"100%", maxWidth:"600px" },
    dropzone: (drag, hasFile) => ({ border:"2px dashed " + (drag ? "#3b82f6" : hasFile ? "#22c55e" : "#444"), borderRadius:"16px", padding:"48px", textAlign:"center", cursor:"pointer", background: drag ? "#0f1f3d" : hasFile ? "#0f2d1a" : "#111", marginBottom:"24px" }),
    label: { color:"#888", fontSize:"12px", letterSpacing:"2px", marginBottom:"12px", textTransform:"uppercase" },
    grid: { display:"grid", gridTemplateColumns:"1fr 1fr 1fr", gap:"12px", marginBottom:"24px" },
    modeBtn: (active) => ({ padding:"16px", borderRadius:"12px", border:"2px solid " + (active ? "white" : "#333"), background: active ? "#1a1a2e" : "#111", textAlign:"center", cursor:"pointer" }),
    btn: (on) => ({ width:"100%", padding:"16px", borderRadius:"12px", border:"none", fontWeight:"bold", fontSize:"18px", cursor: on ? "pointer" : "not-allowed", background: on ? "#2563eb" : "#1a1a1a", color: on ? "white" : "#444", marginBottom:"16px" }),
    error: { background:"#2d0f0f", border:"1px solid #ef4444", borderRadius:"12px", padding:"16px", color:"#fca5a5", marginBottom:"16px" },
    progress: { background:"#222", borderRadius:"999px", height:"10px", marginBottom:"8px" },
    bar: (p) => ({ background:"#3b82f6", height:"10px", borderRadius:"999px", width: p + "%", transition:"width 0.5s" }),
    success: { background:"#0f2d1a", border:"1px solid #22c55e", borderRadius:"16px", padding:"24px", textAlign:"center" },
    dl: { display:"inline-block", background:"#16a34a", color:"white", padding:"12px 32px", borderRadius:"12px", fontWeight:"bold", textDecoration:"none" },
    reset: { marginTop:"12px", background:"none", border:"none", color:"#666", cursor:"pointer", fontSize:"14px" },
    footer: { color:"#333", fontSize:"13px", marginTop:"64px" }
  }

  return (
    <div style={S.page}>
      <div style={{ textAlign:"center", marginBottom:"40px" }}>
        <h1 style={{ fontSize:"48px", fontWeight:"bold", margin:0 }}>🖐️ PalmGuard</h1>
        <p style={{ color:"#888", fontSize:"18px", marginTop:"8px" }}>Protect your biometric data in videos</p>
      </div>

      <div style={S.wrap}>

        <div style={S.dropzone(dragOver, !!file)} onClick={() => inputRef.current.click()} onDragOver={(e) => { e.preventDefault(); setDragOver(true) }} onDragLeave={() => setDragOver(false)} onDrop={handleDrop}>
          <input ref={inputRef} type="file" accept="video/*" style={{ display:"none" }} onChange={(e) => handleFile(e.target.files[0])} />
          {file ? (
            <div>
              <p style={{ fontSize:"24px", color:"#22c55e" }}>✅ Video Ready</p>
              <p style={{ color:"#ccc", marginTop:"8px" }}>{file.name}</p>
              <p style={{ color:"#666", fontSize:"14px" }}>{(file.size/1024/1024).toFixed(1)} MB — click to change</p>
            </div>
          ) : (
            <div>
              <p style={{ fontSize:"48px", margin:0 }}>🎬</p>
              <p style={{ fontSize:"20px", fontWeight:"600", margin:"12px 0 8px" }}>Drop your video here</p>
              <p style={{ color:"#666" }}>or click to browse</p>
              <p style={{ color:"#444", fontSize:"13px", marginTop:"8px" }}>mp4, mov, avi, mkv, webm</p>
            </div>
          )}
        </div>

        <p style={S.label}>Protection Mode</p>
        <div style={S.grid}>
          {modes.map((m) => (
            <div key={m} style={S.modeBtn(mode === m)} onClick={() => setMode(m)}>
              <p style={{ fontSize:"28px", margin:0 }}>{icons[m]}</p>
              <p style={{ fontWeight:"600", margin:"8px 0 4px", textTransform:"capitalize" }}>{m}</p>
              <p style={{ color:"#666", fontSize:"12px", margin:0 }}>{descs[m]}</p>
            </div>
          ))}
        </div>

        {error && <div style={S.error}>❌ {error}</div>}

        {status === "processing" && (
          <div style={{ marginBottom:"16px" }}>
            <div style={{ display:"flex", justifyContent:"space-between", color:"#888", fontSize:"14px", marginBottom:"8px" }}>
              <span>Processing video...</span><span>{progress}%</span>
            </div>
            <div style={S.progress}><div style={S.bar(progress)} /></div>
            <p style={{ color:"#555", fontSize:"12px", textAlign:"center", marginTop:"8px" }}>This may take a few minutes...</p>
          </div>
        )}

        {status !== "processing" && (
          <button style={S.btn(!!file)} onClick={handleProcess} disabled={!file}>
            🛡️ Protect Video
          </button>
        )}

        {status === "done" && outputUrl && (
          <div style={S.success}>
            <p style={{ color:"#22c55e", fontSize:"22px", fontWeight:"bold", margin:"0 0 8px" }}>✅ Video Protected!</p>
            <p style={{ color:"#888", marginBottom:"16px" }}>Palm and fingerprint data has been protected</p>
            <a href={outputUrl} download="protected_video.mp4" style={S.dl}>⬇️ Download Protected Video</a>
            <br />
            <button style={S.reset} onClick={handleReset}>Process another video</button>
          </div>
        )}

      </div>
      <p style={S.footer}>PalmGuard — Your biometric data stays private</p>
    </div>
  )
}
