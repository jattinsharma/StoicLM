import { useState, useEffect } from 'react'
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
