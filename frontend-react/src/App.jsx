import { useEffect, useRef, useState } from 'react'
import ReactMarkdown from 'react-markdown'
import {
  LayoutDashboard, Activity, Scan, Shirt, MessageSquare, BarChart3,
  Sun, Moon, Code, Layers, ArrowUpRight, Upload, Send, Sparkles,
  Database, Package, FileText, Loader2, AlertCircle, CheckCircle2,
} from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, LineChart, Line, CartesianGrid, ReferenceLine } from 'recharts'
import './App.css'

const API = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')
const REPO = 'https://github.com/RNeoMM/flipkart-order-intelligence'
const navigation = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'risk', label: 'Return Risk', icon: Activity },
  { id: 'product', label: 'Product Classifier', description: 'Product image recognition', icon: Scan },
  { id: 'fashion', label: 'Fashion Classifier', description: 'Fashion image recognition', icon: Shirt },
  { id: 'assistant', label: 'AI Assistant', icon: MessageSquare },
  { id: 'metrics', label: 'Model Metrics', icon: BarChart3 },
  { id: 'architecture', label: 'Architecture & Demo', icon: Layers },
]
const sampleOrder = {
  price_inr: 1999, discount_pct: 20, customer_tenure_days: 180,
  num_previous_orders: 4, num_previous_returns: 1, delivery_distance_km: 120,
  delivery_days: 4, is_weekend_order: 0, rating_given: 4,
  product_category: 'Apparel', payment_method: 'COD',
}
const orderFields = [
  { key: 'price_inr', label: 'Product price (₹)', min: 0.01, step: 0.01 },
  { key: 'discount_pct', label: 'Discount (%)', min: 0, max: 100, step: 0.1 },
  { key: 'customer_tenure_days', label: 'Customer tenure (days)', min: 0 },
  { key: 'num_previous_orders', label: 'Previous orders', min: 0 },
  { key: 'num_previous_returns', label: 'Previous returns', min: 0 },
  { key: 'delivery_distance_km', label: 'Delivery distance (km)', min: 0, step: 0.1 },
  { key: 'delivery_days', label: 'Delivery days', min: 0, step: 0.1 },
  { key: 'rating_given', label: 'Customer rating (optional)', min: 1, max: 5, step: 0.1 },
]
const modes = { gemini: 'Gemini + RAG', local_fallback: 'Local policy fallback', no_context: 'No relevant policy found', model_tool: 'Local ML model' }
const pct = (value, digits = 2) => `${(Number(value) * 100).toFixed(digits)}%`

async function apiRequest(path, body, isFile = false) {
  const response = await fetch(`${API}${path}`, {
    method: 'POST',
    headers: isFile ? undefined : { 'Content-Type': 'application/json' },
    body: isFile ? body : JSON.stringify(body),
    signal: AbortSignal.timeout(60000),
  })
  const data = await response.json().catch(() => ({}))
  if (!response.ok || data.success !== true) {
    const detail = Array.isArray(data.detail) ? data.detail.map(item => item.msg).join(', ') : data.detail
    throw new Error(typeof detail === 'string' ? detail : `Request failed (${response.status})`)
  }
  return data
}
function errorText(error) {
  if (error.name === 'TimeoutError') return 'The request took too long. Check the backend and try again.'
  if (error instanceof TypeError) return 'Could not connect to the backend. Check that FastAPI is running and try again.'
  return error.message || 'Something went wrong. Please try again.'
}
function ErrorMessage({ error }) {
  return error ? <div className="error-message" role="alert"><AlertCircle size={18} /><span>{error}</span></div> : null
}
function PageHeading({ title, description }) {
  return <div className="page-heading"><span className="eyebrow">INTELLIGENCE WORKSPACE</span><h1>{title}</h1><p>{description}</p></div>
}
function EmptyState({ icon: Icon, title, text }) {
  return <div className="empty-state"><Icon size={40} /><h3>{title}</h3><p>{text}</p></div>
}
function StatCard({ icon: Icon, label, value, description }) {
  return <div className="panel stat-card"><div className="icon-box"><Icon size={20} /></div><span className="muted">{label}</span><h2>{value}</h2><small>{description}</small></div>
}
function Overview({ navigate }) {
  const features = [
    ['risk', 'Return-risk intelligence', 'Analyze order attributes with our Random Forest model.', Activity],
    ['product', 'Product classification', 'Identify ten e-commerce categories using transfer learning.', Scan],
    ['fashion', 'Fashion recognition', 'Explore ten Fashion-MNIST categories.', Shirt],
    ['assistant', 'Generative AI assistant', 'Ask policy questions using Gemini, FAISS and LangGraph.', Sparkles],
  ]
  return <>
    <PageHeading title="Intelligence overview" description="An end-to-end machine learning and generative AI platform." />
    <div className="hero">
      <div className="hero-content"><span className="hero-tag">AI-POWERED E-COMMERCE</span><h2>Better insights.<br />Intelligent decisions.</h2><p>Predictive analytics, computer vision and retrieval-augmented generation in one workspace.</p><button className="hero-button" onClick={() => navigate('assistant')}>Explore AI Assistant <ArrowUpRight size={17} /></button></div>
      <div className="hero-art" aria-hidden="true"><Layers size={85} strokeWidth={1} /></div>
    </div>
    <div className="stats-grid">
      <StatCard icon={Database} label="Synthetic order records" value="6,000" description="Return-risk dataset" />
      <StatCard icon={Package} label="Product categories" value="10" description="E-commerce classifier" />
      <StatCard icon={Scan} label="Fashion test accuracy" value="87.2%" description="Fashion-MNIST" />
      <StatCard icon={FileText} label="Policy documents" value="15" description="Demonstration knowledge base" />
    </div>
    <div className="panel arch-overview-link"><div><h3>Explore the complete system</h3><p className="muted small-text">Architecture, API flows and an interactive walkthrough for reviewers.</p></div><button className="secondary-button" onClick={() => navigate('architecture')}>Start guided demo <ArrowUpRight size={16}/></button></div>
    <div className="section-heading"><h2>Explore AI capabilities</h2><p>Choose an intelligence module to get started.</p></div>
    <div className="feature-grid">{features.map(([id, title, description, Icon]) => <button key={id} className="panel feature-card" onClick={() => navigate(id)}><div className="icon-box"><Icon size={21} /></div><h3>{title}</h3><p>{description}</p><span className="feature-link">Open module <ArrowUpRight size={15} /></span></button>)}</div>
    <div className="panel"><h3>Technology stack</h3><div className="tech-list">{['Python', 'FastAPI', 'React', 'Scikit-learn', 'PyTorch', 'ResNet-18', 'FAISS', 'LangGraph', 'Gemini'].map(tech => <span key={tech}>{tech}</span>)}</div></div>
  </>
}
function signedPoints(value) {
  return `${value > 0 ? '+' : value < 0 ? '−' : ''}${Math.abs(value).toFixed(2)} pp`
}
function FactorRows({ factors }) {
  const max = Math.max(0.000001, ...factors.map(factor => Math.abs(factor.percentage_points)))
  return <div className="shap-factors">
    {factors.map(factor => {
      const value = factor.percentage_points
      const direction = value > 0 ? 'raises' : value < 0 ? 'lowers' : 'neutral'
      const width = `${Math.abs(value) / max * 50}%`
      return <div className="shap-factor" key={factor.feature}>
        <div className="shap-factor-label"><span>{factor.label || factor.feature}{factor.selected_value != null && <small> · {String(factor.selected_value).replaceAll('_', ' ')}</small>}</span><strong className={`shap-${direction}`}>{signedPoints(value)}</strong></div>
        <div className="shap-factor-track" aria-hidden="true"><div className={`shap-factor-bar ${direction}`} style={{ width, left: value < 0 ? `calc(50% - ${width})` : '50%' }} /></div>
      </div>
    })}
    <div className="shap-axis"><span>← Lowers model score</span><span>Raises model score →</span></div>
  </div>
}
function ShapExplanation({ explanation }) {
  return <div className="shap-content">
    <p className="small-text muted">Largest grouped feature contributions for this order, measured in percentage points (pp).</p>
    <h3>Top 3 contributing factors</h3>
    <FactorRows factors={explanation.top_factors} />
    <div className="shap-breakdown">
      <h3>Prediction breakdown</h3>
      <div className="result-details">
        <div><span>Baseline model score</span><strong>{pct(explanation.baseline_score)}</strong></div>
        <div><span>Net impact of all features</span><strong className={explanation.total_contribution > 0 ? 'shap-raises' : 'shap-lowers'}>{signedPoints(explanation.total_contribution * 100)}</strong></div>
        <div><span>Final model score</span><strong>{pct(explanation.model_score)}</strong></div>
      </div>
      <div className="shap-verified"><CheckCircle2 size={16} /> Additivity verified</div>
      <p className="small-text muted">Reconstruction error: {explanation.additivity_error.toExponential(2)}</p>
    </div>
    <details className="shap-details">
      <summary>All {explanation.grouped_feature_count} grouped factors</summary>
      <FactorRows factors={explanation.grouped_features} />
    </details>
    <details className="shap-details">
      <summary>Technical details · {explanation.transformed_feature_count} model features</summary>
      <div className="result-details">
        <div><span>Method</span><strong>{explanation.method}</strong></div>
        <div><span>Explained class</span><strong>{explanation.explained_class} (Returned)</strong></div>
        <div><span>Reconstructed score</span><strong>{pct(explanation.reconstructed_score)}</strong></div>
      </div>
      <div className="shap-raw"><FactorRows factors={explanation.transformed_features || []} /></div>
    </details>
    <div className="notice">{explanation.disclaimer || 'SHAP explains model behavior, not causal relationships. Synthetic order data only.'} The baseline is a model reference, not the observed return rate.</div>
  </div>
}
function ReturnRisk({ onOrderPredicted }) {
  const [order, setOrder] = useState({ ...sampleOrder })
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [explanation, setExplanation] = useState(null)
  const [explanationError, setExplanationError] = useState('')
  const [explaining, setExplaining] = useState(false)
  const [analyzedOrder, setAnalyzedOrder] = useState(null)
  const busy = loading || explaining
  function resetResults() {
    setResult(null); setError(''); setExplanation(null)
    setExplanationError(''); setAnalyzedOrder(null)
  }
  function update(key, value) {
    setOrder(previous => ({ ...previous, [key]: value }))
    resetResults()
  }
  async function fetchExplanation(payload, prediction) {
    setExplaining(true); setExplanation(null); setExplanationError('')
    try {
      const data = await apiRequest('/api/explain-risk', payload)
      const exp = data.explanation
      if (!exp || !Array.isArray(exp.grouped_features) || !Array.isArray(exp.top_factors) ||
          !['model_score', 'baseline_score', 'total_contribution', 'reconstructed_score', 'additivity_error'].every(key => Number.isFinite(exp[key])) ||
          !exp.grouped_features.every(factor => Number.isFinite(factor.percentage_points)) ||
          !exp.top_factors.every(factor => Number.isFinite(factor.percentage_points))) {
        throw new Error('The backend returned an unexpected explanation.')
      }
      if (!exp.additivity_passed || Math.abs(exp.model_score - prediction.return_probability) > 1e-5 || Math.abs(exp.reconstructed_score - prediction.return_probability) > 1e-5) {
        throw new Error('The explanation could not be verified against this prediction. Run the analysis again.')
      }
      setExplanation(exp)
    } catch (error) { setExplanationError(errorText(error)) }
    finally { setExplaining(false) }
  }
  async function predict(event) {
    event.preventDefault()
    if (busy) return
    resetResults()
    const payload = { ...order }
    for (const { key } of orderFields) payload[key] = key === 'rating_given' && order[key] === '' ? null : Number(order[key])
    payload.is_weekend_order = Number(order.is_weekend_order)
    if (payload.num_previous_returns > payload.num_previous_orders) { setError('Previous returns cannot exceed previous orders.'); return }
    setLoading(true)
    try {
      const data = await apiRequest('/api/return-risk', payload)
      if (!data.prediction || !Number.isFinite(data.prediction.return_probability)) throw new Error('The backend returned an unexpected prediction.')
      setResult(data.prediction)
      setAnalyzedOrder(payload)
      onOrderPredicted(payload)
      await fetchExplanation(payload, data.prediction)
    }
    catch (error) { setError(errorText(error)) }
    finally { setLoading(false) }
  }
  return <>
    <PageHeading title="Return-risk intelligence" description="Predict return risk and inspect the features influencing each model score with SHAP." />
    <div className="two-column">
      <form className="panel" onSubmit={predict}>
        <div className="panel-heading"><h2>Order information</h2><button type="button" className="secondary-button" disabled={busy} onClick={() => { setOrder({ ...sampleOrder }); resetResults() }}>Load sample</button></div>
        <fieldset disabled={busy} className="form-grid">
          {orderFields.map(field => <label key={field.key}>{field.label}<input type="number" value={order[field.key]} min={field.min} max={field.max} step={field.step || 1} required={field.key !== 'rating_given'} onChange={event => update(field.key, event.target.value)} /></label>)}
          <label>Product category<select value={order.product_category} onChange={event => update('product_category', event.target.value)}>{['Apparel', 'Electronics', 'Home', 'Footwear', 'Beauty'].map(value => <option key={value}>{value}</option>)}</select></label>
          <label>Payment method<select value={order.payment_method} onChange={event => update('payment_method', event.target.value)}>{['COD', 'Prepaid_Card', 'Prepaid_UPI', 'Wallet'].map(value => <option key={value}>{value}</option>)}</select></label>
          <label>Weekend order<select value={order.is_weekend_order} onChange={event => update('is_weekend_order', event.target.value)}><option value={0}>No</option><option value={1}>Yes</option></select></label>
        </fieldset>
        <ErrorMessage error={error} /><button className="primary-button full-width" disabled={busy}>{loading ? <Loader2 size={18} className="spin" /> : <Activity size={18} />}{explaining ? 'Calculating explanation...' : loading ? 'Analyzing order...' : 'Predict & explain return risk'}</button>
      </form>
      <div className="risk-output"><div className="panel"><h2>Prediction results</h2>{result ? <div className="risk-result">
        <div className={`risk-ring ${result.risk_bucket.toLowerCase()}`} style={{ '--progress': `${result.return_probability * 100}%` }}><div className="ring-inner"><strong>{pct(result.return_probability)}</strong><span>Model score</span></div></div>
        <span className={`risk-tag ${result.risk_bucket.toLowerCase()}`}>{result.risk_bucket} return risk</span>
        <div className="result-details"><div><span>Model</span><strong>{result.model}</strong></div><div><span>Medium-risk threshold</span><strong>{pct(result.medium_cut, 0)}</strong></div><div><span>High-risk threshold</span><strong>{pct(result.high_cut, 0)}</strong></div></div>
        <div className="notice">Experimental model trained on synthetic order data. Scores are not guaranteed real-world return probabilities.</div>
      </div> : <EmptyState icon={loading ? Loader2 : Activity} title={loading ? 'Analyzing order...' : 'No prediction yet'} text="Complete the order form to generate an analysis." />}</div>
        {result && <div className="panel shap-panel" aria-busy={explaining}>
          <div className="shap-heading"><h2>Why this prediction?</h2><span className="shap-method">SHAP</span></div>
          {explaining ? <div className="shap-loading" role="status"><Loader2 size={18} className="spin" /> Calculating feature contributions...</div> : explanation ? <ShapExplanation explanation={explanation} /> : <>
            <ErrorMessage error={explanationError} />
            <p className="small-text muted">Your prediction is still available. Retry to calculate the explanation.</p>
            <button type="button" className="secondary-button full-width" disabled={busy || !analyzedOrder} onClick={() => fetchExplanation(analyzedOrder, result)}>Retry explanation</button>
          </>}
        </div>}
      </div>
    </div>
  </>
}
function ImageClassifier({ fashion = false }) {
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  useEffect(() => { if (!file) { setPreview(''); return } const url = URL.createObjectURL(file); setPreview(url); return () => URL.revokeObjectURL(url) }, [file])
  function selectFile(selected) {
    setError(''); setResult(null); setFile(null)
    if (!selected) return
    if (selected.size > 5 * 1024 * 1024) { setError('Please select an image of 5 MB or smaller.'); return }
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(selected.type)) { setError('Please select a JPEG, PNG or WEBP image.'); return }
    setFile(selected)
  }
  async function classify() {
    if (!file || loading) return
    setLoading(true); setError(''); setResult(null)
    const formData = new FormData(); formData.append('file', file)
    try { const data = await apiRequest(fashion ? '/api/classify-fashion' : '/api/classify-image', formData, true); setResult(data.prediction) }
    catch (error) { setError(errorText(error)) }
    finally { setLoading(false) }
  }
  const chartData = result ? Object.entries(result.all_probs).sort((a, b) => b[1] - a[1]).map(([name, value]) => ({ name, score: value * 100 })) : []
  return <>
    <PageHeading title={fashion ? 'Fashion classifier' : 'Product classifier'} description={fashion ? 'Classify Fashion-MNIST-style clothing and accessory images.' : 'Identify e-commerce product categories using ResNet-18.'} />
    <div className="two-column">
      <div className="panel"><h2>Upload an image</h2>
        <label className="upload-area" onDragOver={event => event.preventDefault()} onDrop={event => { event.preventDefault(); if (!loading) selectFile(event.dataTransfer.files[0]) }}>
          <input type="file" aria-label="Select product image" accept="image/jpeg,image/png,image/webp" disabled={loading} onChange={event => { selectFile(event.target.files[0]); event.target.value = '' }} />
          {preview ? <img src={preview} alt="Uploaded product preview" /> : <><Upload size={38} /><h3>Drag and drop your image</h3><p>or click to browse files</p><small>JPEG, PNG or WEBP · Maximum 5 MB</small></>}
        </label>
        {file && <p className="file-name">{file.name}</p>}
        <ErrorMessage error={error} /><button className="primary-button full-width" disabled={!file || loading} onClick={classify}>{loading ? <Loader2 size={18} className="spin" /> : <Scan size={18} />}{loading ? 'Classifying...' : 'Classify image'}</button>
        <div className="notice">{fashion ? 'Use Fashion-MNIST-style images. This model is not optimized for ordinary clothing photographs.' : 'Experimental ten-category classifier. Predictions should be reviewed before use.'}</div>
      </div>
      <div className="panel"><h2>Classification results</h2>{result ? <>
        <div className="classification-result"><span className="muted">Predicted category</span><h2>{result.label}</h2><strong>{pct(result.confidence)}</strong><small>{result.model} · Model score</small></div>
        <h3 className="chart-heading">Top five categories</h3>
        <div className="chart-container"><ResponsiveContainer width="100%" height={250}><BarChart data={chartData.slice(0, 5)} layout="vertical" margin={{ left: 5, right: 12 }}><XAxis type="number" domain={[0, 100]} tickFormatter={value => `${value}%`} tick={{ fontSize: 11, fill: 'var(--muted)' }} /><YAxis type="category" dataKey="name" width={110} tick={{ fontSize: 10, fill: 'var(--muted)' }} /><Tooltip formatter={value => [`${Number(value).toFixed(2)}%`, 'Model score']} contentStyle={{ background: 'var(--panel)', border: '1px solid var(--border)', borderRadius: 10, color: 'var(--text)' }} labelStyle={{ color: 'var(--text)' }} itemStyle={{ color: 'var(--text)' }} /><Bar dataKey="score" fill="#818cf8" radius={[0, 6, 6, 0]} /></BarChart></ResponsiveContainer></div>
        <details className="all-scores"><summary>View all category scores</summary>{chartData.map(item => <div className="score-row" key={item.name}><span>{item.name}</span><strong>{item.score > 0 && item.score < 0.01 ? '<0.01%' : `${item.score.toFixed(2)}%`}</strong></div>)}</details>
        <p className="muted small-text">Model scores do not guarantee prediction correctness.</p>
      </> : <EmptyState icon={loading ? Loader2 : Scan} title={loading ? 'Classifying image...' : 'No classification yet'} text="Upload an image to view its predicted category." />}</div>
    </div>
  </>
}
const combinedQuestion = "Analyze this order's return risk and applicable policy."
const demoOrders = [
  { id: '1042', label: '#1042 — Apparel', features: { ...sampleOrder } },
  { id: '1043', label: '#1043 — Electronics', features: { ...sampleOrder, price_inr: 14999, discount_pct: 10, customer_tenure_days: 420, num_previous_orders: 12, num_previous_returns: 0, delivery_distance_km: 60, delivery_days: 2, rating_given: 5, product_category: 'Electronics', payment_method: 'Prepaid_UPI' } },
  { id: '1044', label: '#1044 — Footwear', features: { ...sampleOrder, price_inr: 2499, discount_pct: 30, customer_tenure_days: 45, num_previous_orders: 3, num_previous_returns: 2, delivery_distance_km: 350, delivery_days: 6, is_weekend_order: 1, rating_given: null, product_category: 'Footwear' } },
  { id: '1045', label: '#1045 — Home', features: { ...sampleOrder, price_inr: 3499, discount_pct: 15, customer_tenure_days: 300, num_previous_orders: 8, num_previous_returns: 1, delivery_days: 3, product_category: 'Home', payment_method: 'Prepaid_Card' } },
]
const chatStorageKey = 'order-intelligence-chat-v3'
const riskQuestion = 'Predict the return risk of this order'
const traceTitles = {
  intent_detection: 'Intent detection', return_risk_tool: 'Return-risk model',
  image_classifier_tool: 'Image classification', policy_retrieval: 'Policy retrieval',
  response_generation: 'Response generation',
}
const extraModes = { ...modes, blocked: 'Request blocked', input_validation: 'Input validation', deterministic: 'Local response' }
function readChat() {
  try {
    const saved = JSON.parse(sessionStorage.getItem(chatStorageKey) || '[]')
    return Array.isArray(saved) ? saved.filter(item => item && typeof item.id === 'string' && typeof item.text === 'string' && ['user', 'assistant'].includes(item.role)).slice(-100) : []
  } catch { return [] }
}
function messageId() { return globalThis.crypto?.randomUUID?.() || `${Date.now()}-${Math.random().toString(36).slice(2)}` }
function displayAnswer(text) {
  return text.replace(/\n\nThese are demonstration policies\. Check your actual order page for official eligibility and conditions\.\s*$/, '')
    .replace(/\n\nRetrieved policy references:\n(?:- [^\n]+(?:\n|$))+\s*$/, '').trim()
}
function TraceDetails({ trace }) {
  if (!Array.isArray(trace) || !trace.length) return null
  return <details className="trace-details">
    <summary>How I answered <span>{trace.length} recorded steps</span></summary>
    <div className="trace-list">
      {trace.map((step, index) => <div className="trace-step" key={`${step.step}-${index}`}>
        <span className={`trace-dot ${step.status === 'completed' ? 'complete' : ''}`} aria-hidden="true">{index + 1}</span>
        <div className="trace-content">
          <div className="trace-heading"><strong>{traceTitles[step.step] || step.step}</strong><span>{String(step.status || 'unknown').replaceAll('_', ' ')}</span></div>
          {step.intent && <small>Intent: {step.intent}</small>}
          {step.model && <small>Model: {step.model}</small>}
          {typeof step.model_score === 'number' && <small>Model score: {pct(step.model_score)}{step.risk_bucket ? ` · ${step.risk_bucket} risk` : ''}</small>}
          {step.label && <small>Category: {step.label}</small>}
          {step.query && <small>Query: {step.query}</small>}
          {typeof step.document_count === 'number' && <small>Documents retrieved: {step.document_count}{step.document_ids?.length ? ` · ${step.document_ids.join(', ')}` : ''}</small>}
          {!!step.retrieval_backends?.length && <small>Backend: {step.retrieval_backends.join(', ')}</small>}
          {step.mode && <small>Mode: {extraModes[step.mode] || step.mode}</small>}
          {step.reason && <small>{step.reason}</small>}
          {step.message && <small>{step.message}</small>}
        </div>
      </div>)}
    </div>
  </details>
}
function ChatMessage({ message, onFeedback }) {
  const [copyStatus, setCopyStatus] = useState('')
  const assistant = message.role === 'assistant'
  const risk = assistant && ['combined_analysis', 'return_risk_tool'].includes(message.source) && typeof message.data?.return_probability === 'number' ? message.data : null
  const timestamp = message.time ? new Date(message.time).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : ''
  async function copy() {
    try { await navigator.clipboard.writeText(message.text); setCopyStatus('Copied') }
    catch { setCopyStatus('Could not copy. Select the text manually.') }
  }
  return <div className={`message-row ${message.role}`}>
    {assistant && <div className="message-avatar"><Sparkles size={18} /></div>}
    <div className="message-bubble">
      {!assistant && message.orderLabel && <div className="message-context">Order context: {message.orderLabel}</div>}
      {risk && <div className="chat-risk-card">
        <div className="chat-risk-heading"><div><small>Return-risk model score</small><strong>{pct(risk.return_probability)}</strong></div><span className={`risk-tag ${String(risk.risk_bucket).toLowerCase()}`}>{risk.risk_bucket} risk</span></div>
        <div className="chat-risk-track"><div style={{width: `${Math.min(100, Math.max(0, risk.return_probability * 100))}%`}} /></div>
        <small>{risk.model} · Synthetic order data, not a guaranteed probability</small>
      </div>}
      <div className="message-text">{assistant ? <ReactMarkdown skipHtml disallowedElements={['img', 'a']} unwrapDisallowed>{displayAnswer(message.text)}</ReactMarkdown> : message.text}</div>
      {!!message.sources?.length && <div className="chat-sources">{message.sources.map(source => <div className="source-card" key={source.doc_id}><FileText size={16} /><div><strong>{source.doc_id} · {source.title}</strong><small>Retrieval similarity: {Number(source.score).toFixed(4)}</small></div></div>)}</div>}
      {assistant && <TraceDetails trace={message.trace} />}
      <div className="message-meta">
        {assistant && <>
          {message.mode && <span className="mode-text">{extraModes[message.mode] || message.mode}</span>}
          <button type="button" className="chat-action" onClick={copy} aria-label="Copy response">Copy</button>
          <button type="button" className="chat-action" aria-pressed={message.feedback === 'up'} onClick={() => onFeedback(message.id, 'up')}>Helpful</button>
          <button type="button" className="chat-action" aria-pressed={message.feedback === 'down'} onClick={() => onFeedback(message.id, 'down')}>Not helpful</button>
        </>}
        {timestamp && <time dateTime={message.time}>{timestamp}</time>}
      </div>
      {copyStatus && <small className="copy-status" role="status">{copyStatus}</small>}
    </div>
  </div>
}
function Assistant({ order, visible }) {
  const chatRef = useRef(null)
  const pendingRef = useRef(false)
  const [messages, setMessages] = useState(readChat)
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [selectedId, setSelectedId] = useState('1042')
  const selected = selectedId === 'last' && order ? { label: 'Last analyzed order', features: order } : demoOrders.find(item => item.id === selectedId)
  const prompts = [
    { label: 'Analyze risk + policy', question: combinedQuestion, needsOrder: true },
    { label: 'Check return risk', question: riskQuestion, needsOrder: true },
    { label: 'Can I return shoes?', question: 'Can I return shoes?' },
    { label: 'How does COD work?', question: 'How does cash on delivery work?' },
    { label: 'Refund status', question: 'How can I check my refund status?' },
  ]
  useEffect(() => {
    try { if (messages.length) sessionStorage.setItem(chatStorageKey, JSON.stringify(messages.slice(-100))); else sessionStorage.removeItem(chatStorageKey) } catch { /* Storage can be disabled by the browser. */ }
  }, [messages])
  useEffect(() => { if (visible && chatRef.current) chatRef.current.scrollTop = chatRef.current.scrollHeight }, [messages.length, loading, visible])
  function feedback(id, value) { setMessages(previous => previous.map(item => item.id === id ? { ...item, feedback: item.feedback === value ? null : value } : item)) }
  async function sendMessage(text) {
    const question = text.trim()
    if (!question || pendingRef.current) return
    if ([combinedQuestion, riskQuestion].includes(question) && !selected) { setError('Select a demo order or your last analyzed order first.'); return }
    pendingRef.current = true
    setInput(''); setError(''); setLoading(true)
    setMessages(previous => [...previous, { id: messageId(), role: 'user', text: question, time: new Date().toISOString(), orderLabel: selected?.label }])
    try {
      const payload = { message: question }
      if (selected) payload.order_features = selected.features
      const data = await apiRequest('/api/chat', payload)
      const response = data.response
      if (!response || typeof response.answer !== 'string') throw new Error('The backend returned an unexpected response.')
      setMessages(previous => [...previous, { id: messageId(), role: 'assistant', text: response.answer, time: new Date().toISOString(), sources: response.sources || [], mode: response.generation_mode, source: response.source, data: response.data || {}, trace: response.execution_trace || [] }])
    } catch (error) { setError(errorText(error)); setInput(question) }
    finally { pendingRef.current = false; setLoading(false) }
  }
  return <>
    <PageHeading title="AI support assistant" description="Analyze demo orders and explore policy-grounded answers with recorded tool execution." />
    <div className="panel chat-panel">
      <div className="chat-header"><div className="icon-box"><Sparkles size={23} /></div><div><h3>Order Intelligence AI</h3><p className="muted">Gemini · LangGraph · FAISS</p></div><button className="secondary-button" disabled={loading} onClick={() => { setMessages([]); setError(''); setInput(''); try { sessionStorage.removeItem(chatStorageKey) } catch { /* Storage unavailable. */ } }}>Clear chat</button></div>
      <div className="order-context-panel">
        <label className="order-context-select"><span>Order context</span><select value={selectedId} disabled={loading} onChange={event => { setSelectedId(event.target.value); setError('') }}><option value="none">No order selected</option>{demoOrders.map(item => <option value={item.id} key={item.id}>{item.label}</option>)}{order && <option value="last">Last analyzed order</option>}</select></label>
        {selected ? <div className="order-context-details"><strong>{Number(selected.features.price_inr).toLocaleString('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 2 })}</strong><span>{selected.features.product_category} · {selected.features.payment_method} · {selected.features.discount_pct}% discount</span></div> : <small className="muted">General policy questions only.</small>}
      </div>
      <div className="chat-messages" ref={chatRef} aria-live="polite">
        {!messages.length && <div className="chat-welcome"><div className="welcome-icon"><Sparkles size={34} /></div><h2>How can I help you?</h2><p>Select a demo order and analyze its risk and applicable policy, or ask a general support question.</p><div className="suggestion-grid">{prompts.slice(0, 4).map(item => <button key={item.question} disabled={loading || (item.needsOrder && !selected)} onClick={() => sendMessage(item.question)}>{item.label}<ArrowUpRight size={15} /></button>)}</div></div>}
        {messages.map(message => <ChatMessage key={message.id} message={message} onFeedback={feedback} />)}
        {loading && <div className="thinking"><Loader2 className="spin" size={17} />Processing your request...</div>}
      </div>
      <div className="chat-composer">
        <ErrorMessage error={error} />
        {messages.length > 0 && <div className="quick-prompts">{prompts.map(item => <button key={item.question} disabled={loading || (item.needsOrder && !selected)} onClick={() => sendMessage(item.question)}>{item.label}</button>)}</div>}
        <form className="chat-input" onSubmit={event => { event.preventDefault(); sendMessage(input) }}><input aria-label="Chat message" value={input} maxLength={2000} onChange={event => setInput(event.target.value)} placeholder="Ask about returns, refunds or order risk..." /><button className="primary-button" disabled={!input.trim() || loading} aria-label="Send message"><Send size={19} /></button></form>
        <p className="chat-disclaimer">Demo policies are not official. Check actual order eligibility. No personal information. Policy queries may be sent to Gemini.</p>
        <p className="chat-disclaimer storage-note">Chat and feedback stay in this browser tab; requests are independent. Clear chat removes the saved transcript.</p>
      </div>
    </div>
  </>
}
const metricDefinitions = [
  ['roc_auc', 'ROC-AUC', 'Ranking ability', false],
  ['average_precision', 'Average precision', 'Precision–recall summary', false],
  ['f1', 'F1 score', 'Precision–recall balance', false],
  ['recall', 'Recall', 'Actual returns detected', true],
  ['precision', 'Precision', 'Correct return alerts', true],
  ['accuracy', 'Accuracy', 'All correct predictions', true],
  ['balanced_accuracy', 'Balanced accuracy', 'Mean class recall', true],
  ['specificity', 'Specificity', 'Actual non-returns detected', true],
]
function validateMetricsReport(data) {
  const e = data.evaluation, r = data.feature_importance, s = data.global_shap
  const fraction = value => Number.isFinite(value) && value >= 0 && value <= 1
  const integer = value => Number.isInteger(value) && value >= 0
  const curve = (rows, x, y) => Array.isArray(rows) && rows.length > 1 && rows.every(p => fraction(p?.[x]) && fraction(p?.[y]))
  const factors = (rows, key) => Array.isArray(rows) && rows.length > 0 && rows.every(p => typeof p?.label === 'string' && Number.isFinite(p[key]) && p[key] >= 0)
  if (!e || !r || !s || !metricDefinitions.every(([key]) => fraction(e.metrics?.[key])) || !fraction(e.threshold) || !fraction(e.test_prevalence) || !fraction(e.majority_baseline?.accuracy) || !integer(e.test_rows) || e.test_rows === 0 || !integer(e.training_rows) || !integer(e.validation_rows) || !integer(e.test_returned_count) || ![e.confusion_matrix?.tn, e.confusion_matrix?.fp, e.confusion_matrix?.fn, e.confusion_matrix?.tp].every(integer) || !curve(e.roc_curve, 'fpr', 'tpr') || !curve(e.precision_recall_curve, 'recall', 'precision') || !factors(r.grouped_features, 'percentage') || !factors(s.grouped_features, 'mean_absolute_percentage_points') || !Number.isFinite(s.max_additivity_error) || s.additivity_passed !== true || s.sample_count !== e.test_rows) {
    throw new Error('Model metrics report is incomplete or invalid. Regenerate the reports and try again.')
  }
  const {tn, fp, fn, tp} = e.confusion_matrix
  if (tn + fp + fn + tp !== e.test_rows || fn + tp !== e.test_returned_count) throw new Error('Confusion matrix does not match the test set.')
  return data
}
function MetricsCurve({ evaluation, pr = false }) {
  const x = pr ? 'recall' : 'fpr', y = pr ? 'precision' : 'tpr'
  const rows = pr ? evaluation.precision_recall_curve : evaluation.roc_curve
  const label = pr ? 'Precision' : 'True positive rate'
  const xLabel = pr ? 'Recall' : 'False positive rate'
  const baseline = pr ? evaluation.test_prevalence : null
  return <div className="panel evaluation-curve">
    <h2>{pr ? 'Precision–recall curve' : 'ROC curve'}</h2>
    <p className="muted small-text">{pr ? `Average precision: ${evaluation.metrics.average_precision.toFixed(4)}` : `ROC-AUC: ${evaluation.metrics.roc_auc.toFixed(4)}`} · {rows.length.toLocaleString()} measured points</p>
    <div className="evaluation-chart" aria-label={`${pr ? 'Precision recall' : 'ROC'} curve`}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={rows} margin={{top: 14, right: 16, bottom: 22, left: 0}}>
          <CartesianGrid stroke="var(--border)" strokeDasharray="3 4" />
          <XAxis dataKey={x} type="number" domain={[0, 1]} ticks={[0,.25,.5,.75,1]} tickFormatter={v => pct(v, 0)} tick={{fill:'var(--muted)',fontSize:11}} label={{value:xLabel,position:'insideBottom',offset:-12,fill:'var(--muted)',fontSize:11}} />
          <YAxis type="number" domain={[0, 1]} ticks={[0,.25,.5,.75,1]} tickFormatter={v => pct(v, 0)} tick={{fill:'var(--muted)',fontSize:11}} width={48} />
          <Tooltip contentStyle={{background:'var(--panel)',border:'1px solid var(--border)',borderRadius:8,color:'var(--text)'}} labelStyle={{color:'var(--muted)'}} labelFormatter={v => `${xLabel}: ${pct(v)}`} formatter={v => [pct(v), label]} />
          {pr ? <ReferenceLine y={baseline} stroke="var(--muted)" strokeDasharray="5 5" /> : <ReferenceLine segment={[{x:0,y:0},{x:1,y:1}]} stroke="var(--muted)" strokeDasharray="5 5" />}
          <Line type="linear" dataKey={y} name={label} stroke="var(--accent)" strokeWidth={2} dot={false} activeDot={{r:4}} isAnimationActive={false} />
        </LineChart>
      </ResponsiveContainer>
    </div>
    <p className="small-text muted">Y-axis: {label}. Dashed line: {pr ? `test return rate (${pct(baseline)})` : 'random ranking (AUC 0.50)'}. Hover over the curve for measured coordinates.</p>
  </div>
}
function MetricsFactors({ report, global = false }) {
  const [expanded, setExpanded] = useState(false)
  const key = global ? 'mean_absolute_percentage_points' : 'percentage'
  const rows = [...report.grouped_features].sort((a,b) => b[key] - a[key])
  const max = Math.max(1e-12, ...rows.map(row => row[key]))
  return <div className="panel evaluation-factors">
    <h2>{global ? 'Global SHAP importance' : 'Random Forest feature importance'}</h2>
    <p className="muted small-text">{global ? `Mean absolute grouped contribution across ${report.sample_count.toLocaleString()} test orders (pp).` : 'Grouped mean decrease in impurity (% of total importance).'}</p>
    <div className="evaluation-factor-list">{rows.slice(0, expanded ? rows.length : 8).map(row => <div key={row.feature} className="evaluation-factor-row">
      <div><span>{row.label}</span><strong>{row[key].toFixed(2)}{global ? ' pp' : '%'}</strong></div>
      <div className="evaluation-factor-track"><div style={{width:`${row[key] / max * 100}%`}} /></div>
    </div>)}</div>
    {rows.length > 8 && <button className="secondary-button" aria-expanded={expanded} onClick={() => setExpanded(v => !v)}>{expanded ? 'Show top 8' : `Show all ${rows.length} features`}</button>}
    <p className="small-text muted">{global ? 'Groups sum one-hot contributions per order before taking the mean absolute value. Magnitudes do not imply direction or causality.' : 'Impurity importance can favor high-cardinality features and distribute importance across correlated inputs.'}</p>
  </div>
}
function RecordedModels() {
  const groups = [
    { title: 'Fashion ResNet-18', description: 'Fashion-MNIST · Test set', metrics: [['Accuracy', '87.2%'], ['Macro F1', '0.8714'], ['Categories', '10'], ['Test images', '10,000']] },
    { title: 'E-commerce ResNet-18', description: 'Shopify product catalogue · Test set', metrics: [['Accuracy', '49.1%'], ['Macro F1', '0.4805'], ['Categories', '10'], ['Test images', '1,000']] },
    { title: 'CLIP experiment', description: 'Zero-shot classification · Validation set', metrics: [['Top-1 accuracy', '51.3%'], ['Top-3 accuracy', '76.8%'], ['Macro F1', '0.5113'], ['Validation images', '1,000']] },
  ]
  return <><div className="section-heading"><h2>Other model experiments</h2><p>Previously recorded results, not fetched from the return-risk reports. Different datasets and evaluation splits are not directly comparable.</p></div><div className="metrics-grid">{groups.map(group => <div className="panel metric-card" key={group.title}><div className="icon-box"><BarChart3 size={22} /></div><h2>{group.title}</h2><p className="muted">{group.description}</p><div className="result-details">{group.metrics.map(([label, value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}</div></div>)}</div><div className="panel"><h2>AI system validation</h2><p className="muted small-text">Previously tested workflows, not live health checks.</p><div className="validation-list">{['Semantic retrieval with FAISS', 'LangGraph intent routing', 'Gemini policy generation', 'Local fallback during simulated API failure', 'FastAPI prediction endpoints'].map(item => <div key={item}><CheckCircle2 size={18} />{item}</div>)}</div></div></>
}
function Metrics() {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    let active = true
    const controller = new AbortController()
    const timeout = setTimeout(() => controller.abort(), 30000)
    async function load() {
      setLoading(true); setError(''); setData(null)
      try {
        const response = await fetch(`${API}/api/model-metrics`, {signal: controller.signal, cache:'no-store'})
        const result = await response.json().catch(() => ({}))
        if (!response.ok || result.success !== true) throw new Error(typeof result.detail === 'string' ? result.detail : `Metrics request failed (${response.status})`)
        const verified = validateMetricsReport(result)
        if (active) setData(verified)
      } catch (err) { if (active) setError(err.name === 'AbortError' ? 'Metrics request timed out. Retry with the backend running.' : errorText(err)) }
      finally { clearTimeout(timeout); if (active) setLoading(false) }
    }
    load()
    return () => { active = false; clearTimeout(timeout); controller.abort() }
  }, [revision])
  const e = data?.evaluation, s = data?.global_shap
  const cm = e?.confusion_matrix
  return <>
    <PageHeading title="Model performance analytics" description="Measured evaluation results and explainability from saved model reports." />
    <div className="evaluation-header"><div><h2>Return-risk model</h2><p className="muted small-text">Random Forest · Report-backed evaluation</p></div><button className="secondary-button" disabled={loading} onClick={() => setRevision(v => v + 1)}>{loading ? 'Loading reports…' : 'Refresh reports'}</button></div>
    {loading && <div className="panel evaluation-status" role="status"><Loader2 className="spin" size={22} /> Loading saved evaluation reports…</div>}
    <ErrorMessage error={error} />
    {error && <p className="small-text muted evaluation-status">Check FastAPI and the three JSON files in part1/reports, then select Refresh reports.</p>}
    {data && <div className="evaluation-stack">
      <div className="panel evaluation-summary"><div><h2>{e.model} · V{e.model_version}</h2><p className="small-text muted">{e.evaluation_split} · {e.test_rows.toLocaleString()} orders · threshold {e.threshold.toFixed(2)}</p></div><a className="secondary-button" href={`${API}/api/model-metrics`} target="_blank" rel="noreferrer">View source JSON <ArrowUpRight size={15}/></a></div>
      <div className="evaluation-kpis">{metricDefinitions.map(([key,label,desc,isPercent]) => <div className="panel evaluation-kpi" key={key}><span className="muted">{label}</span><strong>{isPercent ? pct(e.metrics[key]) : e.metrics[key].toFixed(4)}</strong><small>{desc}</small></div>)}</div>
      <div className="metrics-grid evaluation-pair">
        <div className="panel"><h2>Confusion matrix</h2><p className="small-text muted">At threshold {e.threshold.toFixed(2)} · rows = actual, columns = predicted</p><table className="evaluation-matrix"><thead><tr><th scope="col">Actual ↓ / Predicted →</th><th scope="col">Not returned</th><th scope="col">Returned</th></tr></thead><tbody><tr><th scope="row">Not returned</th><td className="matrix-correct"><strong>{cm.tn}</strong><small>True negatives</small></td><td className="matrix-error"><strong>{cm.fp}</strong><small>False positives</small></td></tr><tr><th scope="row">Returned</th><td className="matrix-error"><strong>{cm.fn}</strong><small>False negatives</small></td><td className="matrix-correct"><strong>{cm.tp}</strong><small>True positives</small></td></tr></tbody></table><p className="small-text muted">Detected {cm.tp} of {e.test_returned_count} actual returns; {cm.fp} false alerts.</p></div>
        <div className="panel"><h2>Evaluation context & baseline</h2><div className="result-details">{[['Training / validation / test',`${e.training_rows} / ${e.validation_rows} / ${e.test_rows}`],['Test return rate',pct(e.test_prevalence)],['Model accuracy',pct(e.metrics.accuracy)],['Majority baseline accuracy',pct(e.majority_baseline.accuracy)],['Threshold selected on',e.threshold_selection_split],['Decision rule',e.threshold_rule]].map(([label,value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}</div><div className="notice">High recall can come with more false alerts. The majority baseline predicts only its majority class. Accuracy alone is not sufficient for imbalanced data.</div></div>
      </div>
      <div className="metrics-grid evaluation-pair"><MetricsCurve evaluation={e}/><MetricsCurve evaluation={e} pr/></div>
      <div className="metrics-grid evaluation-pair"><MetricsFactors report={data.feature_importance}/><MetricsFactors report={s} global/></div>
      <div className="panel"><h2>Global SHAP verification</h2><div className="result-details">{[['Orders explained',s.sample_count.toLocaleString()],['Grouped / transformed features',`${s.grouped_feature_count} / ${s.transformed_feature_count}`],['Baseline model score',pct(s.baseline_score)],['Maximum additivity error',s.max_additivity_error.toExponential(3)],['Additivity check',s.additivity_passed ? 'Passed' : 'Failed']].map(([label,value]) => <div key={label}><span>{label}</span><strong>{value}</strong></div>)}</div><p className="small-text muted">Additivity confirms reconstruction of model scores, not predictive accuracy or causal validity.</p></div>
      <div className="panel"><h2>Reproducibility & limitations</h2><p className="notice">{e.limitations} This experimental system is not validated for production business decisions. Reports describe the saved model evaluation, not live monitoring.</p><details className="evaluation-provenance"><summary>Dataset and model fingerprints</summary><p>Random state: {e.random_state}</p><p>Model SHA-256: <code>{e.model_sha256}</code></p><p>Dataset SHA-256: <code>{e.dataset_sha256}</code></p></details></div>
    </div>}
    <RecordedModels />
  </>
}
const demoGuide = [
  { id: 'risk', title: 'Predict and explain an order', instruction: 'Open Return Risk, select Load sample, then Predict & explain return risk.', expected: '63.46% model score, High risk, and SHAP additivity verified for the unchanged sample.', concept: 'Feature engineering, Random Forest, decision threshold, local SHAP.', icon: Activity },
  { id: 'assistant', title: 'Combine prediction with policy retrieval', instruction: 'Select demo order #1042 — Apparel and click Analyze risk + policy. Expand How I answered.', expected: 'A risk assessment, retrieved demo policy reference and actual execution trace. Gemini may use a local fallback.', concept: 'LangGraph routing, model tools, FAISS retrieval, grounded response generation.', icon: MessageSquare },
  { id: 'product', title: 'Classify a product image', instruction: 'Upload an ordinary product JPEG, PNG or WEBP (up to 5 MB) and click Classify image.', expected: 'Predicted e-commerce category and ranked model scores. The output depends on the image.', concept: 'ResNet-18 transfer learning, RGB preprocessing and multiclass classification.', icon: Scan },
  { id: 'fashion', title: 'Explore the Fashion-MNIST classifier', instruction: 'Upload a Fashion-MNIST-style grayscale clothing or accessory image, then classify it.', expected: 'One of ten fashion categories and ranked scores. Ordinary RGB product photos are out of domain.', concept: 'Transfer learning, fine-tuning and domain shift.', icon: Shirt },
  { id: 'metrics', title: 'Review evidence and limitations', instruction: 'Open Model Metrics, compare ROC and PR curves, confusion matrix and both global importance charts.', expected: 'ROC-AUC 0.6284, recall 78.02%, precision 27.03% and 1,200 verified SHAP explanations for the current reports.', concept: 'Class imbalance, threshold trade-offs, test evaluation and global explainability.', icon: BarChart3 },
]
const architecturePaths = [
  { title: 'Predictive analytics', icon: Activity, endpoints: ['POST /api/return-risk', 'POST /api/explain-risk'], steps: ['Input validation and feature engineering', 'ColumnTransformer → Random Forest', 'Model score, risk bucket and SHAP TreeExplainer'], detail: 'Saved scikit-learn pipeline; no model training during inference.' },
  { title: 'Computer vision', icon: Scan, endpoints: ['POST /api/classify-image', 'POST /api/classify-fashion'], steps: ['Image validation and preprocessing', 'Separate ResNet-18 model for each domain', 'Category and class scores'], detail: 'E-commerce and Fashion-MNIST checkpoints are separate.' },
  { title: 'AI support assistant', icon: MessageSquare, endpoints: ['POST /api/chat'], steps: ['LangGraph intent routing', 'Risk tool and/or semantic policy retrieval', 'Gemini generation or local fallback; sources and trace'], detail: '15 demonstration policy documents; FAISS with TF-IDF fallback.' },
  { title: 'Evaluation analytics', icon: BarChart3, endpoints: ['GET /api/model-metrics'], steps: ['Read saved evaluation JSON reports', 'Validate report consistency', 'Metrics, confusion matrix, curves and global importance'], detail: 'Offline evaluation artifacts, not live production monitoring.' },
]
function Architecture({ navigate, completed, setCompleted, backend }) {
  const count = completed.length
  function toggle(id) { setCompleted(old => old.includes(id) ? old.filter(item => item !== id) : [...old, id]) }
  return <>
    <PageHeading title="System architecture & guided demo" description="Explore how the models, API, retrieval system and user interface work together." />
    <div className="panel arch-intro"><div><span className="eyebrow">PROJECT WALKTHROUGH</span><h2>One workspace, four intelligence pipelines</h2><p className="muted small-text">Independent educational project. Local inference and saved reports are served through FastAPI; policy generation can call Gemini.</p></div><a className="secondary-button" href={`${API}/docs`} target="_blank" rel="noreferrer">API documentation <ArrowUpRight size={15}/></a></div>
    <section className="panel arch-diagram" aria-label="System architecture">
      <div className="section-heading"><h2>Request and response architecture</h2><p>Requests travel from the browser to the API and the selected pipeline. Results return as JSON.</p></div>
      <div className="arch-node arch-main"><LayoutDashboard size={24}/><div><h3>React + Vite frontend</h3><p>Forms · uploads · chat · analytics dashboard</p></div></div>
      <div className="arch-connector" aria-hidden="true"><span>↓↑</span> HTTP / JSON · multipart images</div>
      <div className="arch-node arch-main"><Code size={24}/><div><h3>FastAPI backend</h3><p>Validation · request routing · inference · report delivery</p></div></div>
      <div className="arch-connector" aria-hidden="true"><span>↓↑</span> Dispatch to the requested module</div>
      <div className="arch-paths">{architecturePaths.map(({title,icon:Icon,endpoints,steps,detail}) => <article className="arch-path" key={title}><div className="arch-path-title"><Icon size={20}/><h3>{title}</h3></div><div className="arch-endpoints">{endpoints.map(endpoint => <code key={endpoint}>{endpoint}</code>)}</div><ol>{steps.map(step => <li key={step}>{step}</li>)}</ol><p>{detail}</p></article>)}</div>
      <div className="arch-connector" aria-hidden="true"><span>↓↑</span> Load artifacts / call configured services</div>
      <div className="arch-resources"><div><Database size={19}/><strong>Local artifacts</strong><small>Model checkpoints · JSON reports · policy documents</small></div><div><Sparkles size={19}/><strong>External generation</strong><small>Gemini API when configured and available; local fallback otherwise</small></div></div>
    </section>
    <section className="panel arch-guide"><div className="arch-guide-head"><div><h2>Guided project demonstration</h2><p className="muted small-text">Complete each module, then return here and mark it reviewed. Progress is kept while this workspace is open.</p></div><button className="secondary-button" onClick={() => setCompleted([])} disabled={!count}>Reset progress</button></div>
      <div className="arch-progress-label"><span>{count} of {demoGuide.length} reviewed</span><strong>{Math.round(count / demoGuide.length * 100)}%</strong></div><progress max={demoGuide.length} value={count} aria-label="Demo walkthrough progress"/>
      {backend !== 'online' && <div className="notice">The backend health check is not currently online. Start FastAPI before testing model and assistant requests.</div>}
      <div className="arch-guide-list">{demoGuide.map(({id,title,instruction,expected,concept,icon:Icon},index) => <article className="arch-guide-step" key={id}><div className="arch-step-number">{String(index+1).padStart(2,'0')}</div><div className="arch-step-body"><div className="arch-path-title"><Icon size={19}/><h3>{title}</h3></div><p>{instruction}</p><p><strong>Expected:</strong> {expected}</p><p className="muted"><strong>Interview concept:</strong> {concept}</p><div className="arch-step-actions"><button className="secondary-button" onClick={() => navigate(id)}>Open module <ArrowUpRight size={15}/></button><label><input type="checkbox" checked={completed.includes(id)} onChange={() => toggle(id)}/> Mark reviewed</label></div></div></article>)}</div>
    </section>
    <div className="panel arch-limitations"><h2>What this demonstration does not claim</h2><p className="notice">Return-risk training uses synthetic data, and its scores are not calibrated real-world probabilities. Model evaluation uses a previously inspected, reconstructed test split. Image recognition is experimental and domain-dependent. Policy documents are illustrative, not official Flipkart policies. SHAP describes model behavior, not causal effects. No real orders, payments or returns are processed.</p></div>
  </>
}

export default function App() {
  const [page, setPage] = useState('overview')
  const [mobileMenu, setMobileMenu] = useState(false)
  const [theme, setTheme] = useState(() => localStorage.getItem('order-theme') === 'light' ? 'light' : 'dark')
  const [backend, setBackend] = useState('checking')
  const [lastOrder, setLastOrder] = useState(null)
  const [demoCompleted, setDemoCompleted] = useState([])
  useEffect(() => { localStorage.setItem('order-theme', theme) }, [theme])
  useEffect(() => {
    let active = true
    async function checkHealth() {
      try { const response = await fetch(`${API}/health`, { signal: AbortSignal.timeout(5000) }); const data = await response.json(); if (active) setBackend(response.ok && data.status === 'healthy' ? 'online' : 'offline') }
      catch { if (active) setBackend('offline') }
    }
    checkHealth(); const timer = setInterval(checkHealth, 15000)
    return () => { active = false; clearInterval(timer) }
  }, [])
  function navigate(id) { setPage(id); setMobileMenu(false); window.scrollTo(0, 0) }
  const currentPage = navigation.find(item => item.id === page)
  return <div className="app" data-theme={theme}>
    <aside className="sidebar">
      <div className="brand"><div className="brand-icon"><Layers size={25} /></div><div><strong>Order Intelligence</strong><span>AI ANALYTICS PLATFORM</span></div></div>
      <button className="mobile-menu-button" aria-expanded={mobileMenu} aria-controls="workspace-navigation" onClick={() => setMobileMenu(!mobileMenu)}>{mobileMenu ? 'Close menu' : 'Open workspace menu'}</button>
      <span className="nav-heading">WORKSPACE</span>
      <nav id="workspace-navigation" aria-label="Workspace" className={mobileMenu ? 'mobile-open' : ''}>{navigation.map(({ id, label, description, icon: Icon }) => <button key={id} className={`nav-item ${page === id ? 'active' : ''}`} onClick={() => navigate(id)} aria-current={page === id ? 'page' : undefined}><Icon size={20} /><span className="nav-label">{label}{description && <small>{description}</small>}</span></button>)}</nav>
      <div className="sidebar-footer"><div className="connection" role="status"><span className={`status-dot ${backend}`} />{backend === 'online' ? 'Backend connected' : backend === 'checking' ? 'Checking backend' : 'Backend offline'}</div><small>Educational portfolio project</small><div className="sidebar-links"><a href={REPO} target="_blank" rel="noreferrer">GitHub</a><a href={`${API}/docs`} target="_blank" rel="noreferrer">API Docs</a></div></div>
    </aside>
    <div className="main-area"><header className="topbar"><div className="breadcrumb">Workspace / <strong>{currentPage.label}</strong></div><div className="header-actions"><span className="demo-badge">Demo data</span><button className="icon-button" aria-label="Toggle color theme" onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>{theme === 'dark' ? <Sun size={20} /> : <Moon size={20} />}</button><a className="icon-button" href={REPO} target="_blank" rel="noreferrer" aria-label="GitHub repository"><Code size={21} /></a></div></header>
      <main className={`main-content ${page === 'assistant' ? 'assistant-page' : ''}`}>
        {page === 'overview' && <Overview navigate={navigate} />}
        {page === 'risk' && <ReturnRisk onOrderPredicted={setLastOrder} />}
        {page === 'product' && <ImageClassifier key="product" />}
        {page === 'fashion' && <ImageClassifier key="fashion" fashion />}
        <div className="assistant-host" hidden={page !== 'assistant'}><Assistant order={lastOrder} visible={page === 'assistant'} /></div>
        {page === 'metrics' && <Metrics />}
        {page === 'architecture' && <Architecture navigate={navigate} completed={demoCompleted} setCompleted={setDemoCompleted} backend={backend} />}
        <footer className="footer">Order Intelligence · Machine Learning & Generative AI<span>Independent educational project, not affiliated with Flipkart.</span></footer>
      </main>
    </div>
  </div>
}
