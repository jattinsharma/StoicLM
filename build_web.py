from pathlib import Path
import base64

# Data URLs for inline SVG
bg64 = b'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgYO1wlD/wAAAABJRU5ErkJggg=='

# Write App.tsx
app = r'''import { useState, useEffect } from 'react'
import { Send, Circle, CheckCircle, Loader2 } from 'lucide-react'
import './index.css'

interface Message { id: string; role: "user" | "assistant"; content: string }
interface Step { id: number; name: string; status: string }

export default function App() {
  const [msgs, setMsgs] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [running, setRunning] = useState(false)
  const [steps] = useState<Step[]>([
    { id: 1, name: 'Idea Agent', status: 'done' },
    { id: 2, name: 'Code Agent', status: 'done' },
    { id: 3, name: 'Review Agent', status: 'done' },
    { id: 4, name: 'Debug Agent', status: 'done' },
    { id: 5, name: 'Design Agent', status: 'done' },
  ])

  useEffect(() => {
    window.scrollTo({ top: document.body.scrollHeight, behavior: 'smooth' })
  }, [msgs])

  const runWorkflow = (goal: string) => {
    if (!goal.trim()) return
    setRunning(true)
    setMsgs(p => [...p, { id: Date.now().toString(), role: 'user', content: goal }])
    let s = 0
    const next = () => {
      s++
      if (s > 5) { setRunning(false); return }
      const names = ['Idea Agent', 'Code Agent', 'Review Agent', 'Debug Agent', 'Design Agent']
      setMsgs(p => [...p, { id: (Date.now() + s).toString(), role: 'assistant', content: `Step ${s}: ${names[s - 1]} completed` }])
      setTimeout(next, 600)
    }
    setTimeout(next, 400)
  }

  return (
    <div className="stoic-app">
      <aside className="stoic-sidebar">
        <h1 className="stoic-brand">Stoic</h1>
        <div className="stoic-workflow">
          {steps.map(s => (
            <div key={s.id} className="step">
              {s.status === 'done' ? <CheckCircle size={16}/> : <Circle size={16}/>}
              <span>{s.name}</span>
            </div>
          ))}
        </div>
      </aside>
      <main className="stoic-main">
        <div className="stoic-chat">
          {msgs.length === 0 && (
            <div className="stoic-empty">
              <h2>Welcome to Stoic</h2>
              <p>Type a goal and watch the agents work.</p>
            </div>
          )}
          {msgs.map(m => (
            <div key={m.id} className={`msg ${m.role}`}>
              {m.content}
            </div>
          ))}
          {running && (
            <div className="msg assistant running">
              <Loader2 size={16} className="spin" /> Agents working...
            </div>
          )}
        </div>
        <div className="stoic-input-bar">
          <input value={input} onChange={e => setInput(e.target.value)}
                 onKeyDown={e => e.key === 'Enter' && runWorkflow(input)} placeholder="Build a calculator app..." />
          <button onClick={() => runWorkflow(input)} disabled={running}><Send size={18} /></button>
        </div>
      </main>
    </div>
  )
}
'''

# CSS
css = r'''
.stoic-app { display: flex; height: 100vh; background: #0d0d12; color: #e6e6ea; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }
.stoic-sidebar { width: 260px; padding: 24px; background: #111118; border-right: 1px solid #222; display: flex; flex-direction: column; }
.stoic-brand { margin: 0 0 24px 0; font-size: 22px; font-weight: 700; letter-spacing: -0.5px; }
.stoic-workflow { display: flex; flex-direction: column; gap: 8px; }
.stoic-workflow .step { display: flex; align-items: center; gap: 8px; padding: 8px 12px; border-radius: 6px; background: #1a1a22; font-size: 14px; color: #aaa; }
.stoic-workflow .step svg { color: #4f46e5; }
.stoic-main { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
.stoic-chat { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 12px; }
.stoic-empty { text-align: center; margin-top: 20vh; color: #666; }
.stoic-chat .msg { max-width: 80%; padding: 12px 16px; border-radius: 12px; font-size: 15px; line-height: 1.5; }
.stoic-chat .msg.user { align-self: flex-end; background: #4f46e5; color: white; }
.stoic-chat .msg.assistant { align-self: flex-start; background: #1e1e2d; color: #ccc; }
.stoic-chat .msg.running { display: flex; align-items: center; gap: 8px; font-style: italic; }
.stoic-input-bar { padding: 16px 20px; border-top: 1px solid #222; display: flex; gap: 12px; }
.stoic-input-bar input { flex: 1; background: #1a1a22; border: 1px solid #333; border-radius: 8px; padding: 12px 16px; color: inherit; font-size: 15px; outline: none; }
.stoic-input-bar input:focus { border-color: #4f46e5; }
.stoic-input-bar button { background: #4f46e5; border: none; border-radius: 8px; padding: 0 20px; color: white; cursor: pointer; display: flex; align-items: center; }
.stoic-input-bar button:disabled { opacity: 0.5; cursor: not-allowed; }
.spin { animation: spin 1s linear infinite; }
@keyframes spin { from { transform: rotate(0deg) } to { transform: rotate(360deg) } }
'''

Path('stoic_web/src/App.tsx').write_text(app, encoding='utf-8')
Path('stoic_web/src/index.css').write_text(css, encoding='utf-8')
print('Web UI files written.')
