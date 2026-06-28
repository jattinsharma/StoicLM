import { useState, useRef, useEffect } from 'react'
import { Plus, MessageSquare, Settings, Mic, Paperclip, Send, ThumbsDown, PanelLeftClose, PanelLeftOpen } from 'lucide-react'
import './index.css'

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
}

function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [isTyping, setIsTyping] = useState(false)
  const [sidebarOpen, setSidebarOpen] = useState(true)
  const [feedbackModal, setFeedbackModal] = useState<{isOpen: boolean, prompt: string, rejected: string}>({isOpen: false, prompt: '', rejected: ''})
  const [feedbackChosen, setFeedbackChosen] = useState('')
  
  const ws = useRef<WebSocket | null>(null)
  const messagesEndRef = useRef<HTMLDivElement>(null)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    ws.current = new WebSocket('ws://localhost:8000/ws')

    ws.current.onmessage = (event) => {
      const data = JSON.parse(event.data)
      
      if (data.type === 'status') {
        setIsTyping(true)
      } else if (data.type === 'chunk') {
        setIsTyping(false)
        setMessages(prev => {
          const lastMsg = prev[prev.length - 1]
          if (lastMsg && lastMsg.role === 'assistant') {
            return [
              ...prev.slice(0, -1),
              { ...lastMsg, content: lastMsg.content + data.message }
            ]
          } else {
            return [...prev, { id: Date.now().toString(), role: 'assistant', content: data.message }]
          }
        })
      } else if (data.type === 'done') {
        setIsTyping(false)
      }
    }

    return () => ws.current?.close()
  }, [])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isTyping])

  const adjustTextareaHeight = () => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
      textareaRef.current.style.height = `${Math.min(textareaRef.current.scrollHeight, 200)}px`
    }
  }

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  const sendMessage = () => {
    if (!input.trim() || !ws.current) return

    setMessages(prev => [...prev, { id: Date.now().toString(), role: 'user', content: input.trim() }])
    ws.current.send(JSON.stringify({ message: input.trim() }))
    setInput('')
    setIsTyping(true)
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto'
    }
  }

  const openFeedback = (rejectedContent: string, index: number) => {
    let prompt = ''
    for (let i = index - 1; i >= 0; i--) {
      if (messages[i].role === 'user') {
        prompt = messages[i].content
        break
      }
    }
    setFeedbackModal({ isOpen: true, prompt, rejected: rejectedContent })
    setFeedbackChosen('')
  }

  const submitFeedback = async () => {
    try {
      await fetch('http://localhost:8000/api/feedback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: feedbackModal.prompt,
          rejected: feedbackModal.rejected,
          chosen: feedbackChosen
        })
      })
      setFeedbackModal({ isOpen: false, prompt: '', rejected: '' })
      // Could show a toast here instead of alert in production
    } catch (e) {
      console.error(e)
    }
  }

  return (
    <div className="app-container">
      {/* Sidebar */}
      <div className={`sidebar ${!sidebarOpen ? 'collapsed' : ''}`}>
        <button className="new-chat-btn">
          <Plus size={18} />
          <span>New chat</span>
        </button>
        
        <div className="sidebar-nav">
          {/* Mock history for now */}
          <div className="sidebar-item">
            <MessageSquare size={16} />
            <span style={{ whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>Phase 5 Architecture</span>
          </div>
          <div className="sidebar-item">
            <MessageSquare size={16} />
            <span style={{ whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>React UI Revamp</span>
          </div>
        </div>
        
        <div className="sidebar-footer">
          <div className="sidebar-item">
            <Settings size={16} />
            <span>Settings</span>
          </div>
        </div>
      </div>

      {/* Main Content */}
      <div className="main-content">
        <button className="header-toggle" onClick={() => setSidebarOpen(!sidebarOpen)}>
          {sidebarOpen ? <PanelLeftClose size={20} /> : <PanelLeftOpen size={20} />}
        </button>

        <div className="chat-container">
          {messages.length === 0 && (
            <div style={{ margin: 'auto', textAlign: 'center', marginTop: '20vh' }}>
              <h2 style={{ fontSize: '2rem', fontWeight: 600, color: 'var(--text-secondary)' }}>What can I help with?</h2>
            </div>
          )}
          
          {messages.map((msg, index) => (
            <div key={msg.id} className={`message-wrapper ${msg.role}`}>
              <div className="message-content-inner">
                <div className={`avatar ${msg.role}`}>
                  {msg.role === 'user' ? 'U' : 'S'}
                </div>
                <div style={{ flex: 1 }}>
                  <div className="message-text">{msg.content}</div>
                  
                  {msg.role === 'assistant' && (
                    <div className="feedback-actions">
                      <button className="feedback-btn" onClick={() => openFeedback(msg.content, index)} title="Train / Fix Model (DPO)">
                        <ThumbsDown size={14} />
                      </button>
                    </div>
                  )}
                </div>
              </div>
            </div>
          ))}
          
          {isTyping && (
            <div className="message-wrapper assistant">
              <div className="message-content-inner">
                <div className="avatar assistant">S</div>
                <div className="typing-indicator">
                  <span></span><span></span><span></span>
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} style={{ height: '40px' }} />
        </div>

        {/* Floating Input Area */}
        <div className="input-container-wrapper">
          <div className="input-area">
            <button className="icon-btn" title="Attach image (Vision)">
              <Paperclip size={20} />
            </button>
            <textarea
              ref={textareaRef}
              value={input}
              onChange={(e) => {
                setInput(e.target.value)
                adjustTextareaHeight()
              }}
              onKeyDown={handleKeyDown}
              placeholder="Message StoicLM..."
              rows={1}
            />
            <button className="icon-btn" style={{ marginRight: '8px' }} title="Voice Input (Jarvis)">
              <Mic size={20} />
            </button>
            <button 
              className="send-btn" 
              onClick={sendMessage}
              disabled={!input.trim()}
            >
              <Send size={16} style={{ marginLeft: '-2px' }} />
            </button>
          </div>
        </div>
      </div>

      {/* DPO Feedback Modal */}
      {feedbackModal.isOpen && (
        <div className="modal-overlay">
          <div className="modal-content">
            <h3>Continuous Learning (DPO)</h3>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', marginBottom: '16px' }}>Provide the <b>ideal</b> response to train StoicLM.</p>
            
            <div className="modal-field">
              <label>Prompt:</label>
              <div className="read-only-text">{feedbackModal.prompt}</div>
            </div>
            
            <div className="modal-field">
              <label>Rejected Response (Model's output):</label>
              <div className="read-only-text">{feedbackModal.rejected}</div>
            </div>
            
            <div className="modal-field">
              <label>Chosen Response (Ideal output):</label>
              <textarea 
                value={feedbackChosen}
                onChange={e => setFeedbackChosen(e.target.value)}
                placeholder="Write exactly how the model SHOULD have responded..."
              />
            </div>
            
            <div className="modal-actions">
              <button className="cancel-btn" onClick={() => setFeedbackModal({ isOpen: false, prompt: '', rejected: '' })}>Cancel</button>
              <button className="save-btn" onClick={submitFeedback} disabled={!feedbackChosen.trim()}>Save Preference Pair</button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
