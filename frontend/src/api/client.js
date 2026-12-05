// 后端 API 封装：REST + POST SSE 解析器。
// SSE 契约（docs/04）：所有事件的 data 为 JSON 编码字符串（token 为 JSON 字符串，
// progress/done 为 JSON 对象）；POST 接口的流式响应用 fetch+ReadableStream 解析
// （浏览器 EventSource 不支持 POST）。

async function req(method, path, body) {
  const resp = await fetch(path, {
    method,
    headers: body !== undefined ? { 'Content-Type': 'application/json' } : undefined,
    body: body !== undefined ? JSON.stringify(body) : undefined,
  })
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`
    try {
      const j = await resp.json()
      if (j.detail) detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch { /* 非 JSON 错误体 */ }
    throw new Error(detail)
  }
  const ct = resp.headers.get('content-type') || ''
  return ct.includes('json') ? resp.json() : resp
}

function parseFrame(frame) {
  let event = 'message'
  let data = ''
  for (const line of frame.split('\n')) {
    if (line.startsWith('event: ')) event = line.slice(7).trim()
    else if (line.startsWith('data: ')) data += line.slice(6)
  }
  if (!data) return null
  try {
    return { event, data: JSON.parse(data) }
  } catch {
    return { event, data }
  }
}

/**
 * 发起 POST SSE 并逐事件回调。
 * @param {string} path 接口路径
 * @param {object|undefined} body 请求体
 * @param {(ev: {event: string, data: any}) => void} onEvent
 * @param {AbortSignal} [signal]
 */
export async function openSSE(path, body, onEvent, signal) {
  const resp = await fetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
    signal,
  })
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`
    try {
      const j = await resp.json()
      if (j.detail) detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail)
    } catch { /* ignore */ }
    throw new Error(detail)
  }
  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    let idx
    while ((idx = buf.indexOf('\n\n')) >= 0) {
      const ev = parseFrame(buf.slice(0, idx))
      buf = buf.slice(idx + 2)
      if (ev) onEvent(ev)
    }
  }
}

export const api = {
  // 项目
  listProjects: () => req('GET', '/api/projects'),
  createProject: (body) => req('POST', '/api/projects', body),
  // 设置页：部分更新（name / style_config）
  patchProject: (id, body) => req('PATCH', `/api/projects/${id}`, body),
  // 全局模型设置（P4.5）：保存后后端即时生效；密钥只返回是否已配置
  llmSettings: () => req('GET', '/api/settings/llm'),
  saveLLMSettings: (body) => req('PUT', '/api/settings/llm', body),
  // 意图路由（纯规则零 LLM）：chat / expand / revise / unclear + needs_confirm
  intent: (id, text) => req('POST', `/api/projects/${id}/intent`, { text }),
  // 分镜表（只读）
  storyboard: (id) => req('GET', `/api/projects/${id}/storyboard`),
  // 剧本全文（纯读）；version 指定版本（对比用）
  script: (id, version) => req('GET', `/api/projects/${id}/script${version ? `?version=${version}` : ''}`),
  // 剧本版本列表（倒序，不含全文）
  scripts: (id) => req('GET', `/api/projects/${id}/scripts`),
  // 对话消息：回放（after_id 增量）/ 本地消息补录
  chatMessages: (id, afterId) => req('GET', `/api/projects/${id}/chat_messages${afterId ? `?after_id=${afterId}` : ''}`),
  postChatMessage: (id, body) => req('POST', `/api/projects/${id}/chat_messages`, body),
  // 角色
  extractCharacters: (id) => req('POST', `/api/projects/${id}/characters/extract`, {}),
  listCharacters: (id) => req('GET', `/api/projects/${id}/characters`),
  charPrompt: (cid) => req('POST', `/api/characters/${cid}/prompt`, {}),
  setRef: (cid, assetId) => req('POST', `/api/characters/${cid}/ref`, { asset_id: assetId }),
  // 出图
  generateCharacter: (cid, body) => req('POST', `/api/characters/${cid}/generate`, body),
  generateShot: (sid, body) => req('POST', `/api/shots/${sid}/generate`, body),
  // 资产
  assets: (id, kind, refId) => {
    const q = new URLSearchParams()
    if (kind) q.set('kind', kind)
    if (refId) q.set('ref_id', refId)
    const s = q.toString()
    return req('GET', `/api/projects/${id}/assets${s ? `?${s}` : ''}`)
  },
  // Comfy
  comfyHealth: () => req('GET', '/api/comfy/health'),
  // 批量出图
  batchGenerate: (id, body) => req('POST', `/api/projects/${id}/generate_batch`, body),
  batchJobs: (id) => req('GET', `/api/projects/${id}/batch_jobs`),
  batchJob: (id, jobId) => req('GET', `/api/projects/${id}/batch_jobs/${jobId}`),
  // 模型下载（工坊）
  forgeProbe: () => req('GET', '/api/comfy/forge/probe'),
  forgeDownload: (entryId) => req('POST', '/api/comfy/forge/download', { entry_id: entryId }),
  forgeJob: (jobId) => req('GET', `/api/comfy/forge/jobs/${jobId}`),
  // 工作流资产（P5.1）
  workflows: (projectId) =>
    req('GET', `/api/workflows${projectId ? `?project_id=${projectId}` : ''}`),
  workflow: (id) => req('GET', `/api/workflows/${id}`),
  workflowUiUrl: (id) => `/api/workflows/${id}/ui.json`,
  workflowSample: (id, seed) => req('POST', `/api/workflows/${id}/sample`, { seed }),
  workflowActivate: (id, active) =>
    req('POST', `/api/workflows/${id}/activate`, { active }),
  workflowDuplicate: (id, projectId, name) =>
    req('POST', `/api/workflows/${id}/duplicate`, { project_id: projectId, name }),
  workflowPatch: (id, body) => req('PATCH', `/api/workflows/${id}`, body),
  workflowDelete: (id) => req('DELETE', `/api/workflows/${id}`),
  // 安装确认（P7）
  installProposal: (pid) => req('GET', `/api/installs/proposals/${pid}`),
  installApprove: (pid) => req('POST', `/api/installs/proposals/${pid}/approve`),
  installReject: (pid) => req('POST', `/api/installs/proposals/${pid}/reject`),
  installJob: (jobId) => req('GET', `/api/installs/jobs/${jobId}`),
  installsInstalled: () => req('GET', '/api/installs/installed'),
  // 流程动作确认（P13.3）：助手发起的扩写/提取/拆分提案
  flowApprove: (id, pid) => req('POST', `/api/projects/${id}/flows/${pid}/approve`, {}),
  flowReject: (id, pid) => req('POST', `/api/projects/${id}/flows/${pid}/reject`, {}),
  flowJob: (id, jobId) => req('GET', `/api/projects/${id}/flows/jobs/${jobId}`),
}

/** 手动导入资产（multipart）。 */
export async function importAsset(projectId, kind, refId, file, prompt) {
  const form = new FormData()
  form.set('project_id', projectId)
  form.set('kind', kind)
  form.set('ref_id', refId)
  form.set('file', file)
  if (prompt) form.set('prompt', prompt)
  const resp = await fetch('/api/assets/import', { method: 'POST', body: form })
  if (!resp.ok) {
    const j = await resp.json().catch(() => ({}))
    throw new Error(j.detail || `${resp.status} ${resp.statusText}`)
  }
  return resp.json()
}

/** 导出漫剧包：触发浏览器下载（zip 流式直下）。 */
export async function exportPackage(projectId, projectName) {
  const resp = await fetch(`/api/projects/${projectId}/export`, { method: 'POST' })
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`
    try {
      const j = await resp.json()
      if (j.detail) detail = j.detail
    } catch { /* ignore */ }
    throw new Error(detail)
  }
  const blob = await resp.blob()
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = `${projectName}-漫剧包.zip`
  a.click()
  URL.revokeObjectURL(url)
}
