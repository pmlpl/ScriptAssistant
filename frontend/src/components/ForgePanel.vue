<script setup>
// 工坊：两胶囊——「工作流」（资产库：启用/停用/复制/样图/删除）与「模型」（档位 + 下载）。
// 打开即探测（零 LLM）；下载是后台任务，关掉面板进度仍在跑，再打开按 job id 续轮询。
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { api } from '../api/client'
import { useWorkbench } from '../stores/workbench'
import Overlay from './Overlay.vue'

const wb = useWorkbench()
const tab = ref('workflows') // 'workflows' | 'models'
const probe = ref(null)
const err = ref('')
const jobs = ref({}) // entryId → forge job
const timers = {}
const workflows = ref([])
const wfErr = ref('')
const busy = ref({}) // workflowId → 文案（进行中的动作）
const confirmDelete = ref(0)

const fmt = (n) => {
  if (!n) return '0 MB'
  return n >= 1 << 30 ? `${(n / (1 << 30)).toFixed(2)} GB` : `${(n / (1 << 20)).toFixed(1)} MB`
}
const pct = (j) => (j?.progress?.total_bytes ? Math.round((j.progress.done_bytes / j.progress.total_bytes) * 100) : 0)
const modeLabel = { txt2img: '基础', hires: '高清', hires_regions: '高清+双人区域' }

async function loadModels() {
  err.value = ''
  try {
    probe.value = await api.forgeProbe()
  } catch (e) {
    err.value = e.message
  }
}

async function loadWorkflows() {
  wfErr.value = ''
  try {
    const r = await api.workflows(wb.project?.id)
    workflows.value = r.workflows || []
  } catch (e) {
    wfErr.value = e.message
  }
}

function poll(entryId, jobId) {
  clearInterval(timers[entryId])
  timers[entryId] = setInterval(async () => {
    try {
      const j = await api.forgeJob(jobId)
      jobs.value[entryId] = j
      if (['done', 'error'].includes(j.status)) {
        clearInterval(timers[entryId])
        if (j.status === 'done') await loadModels()
      }
    } catch {
      clearInterval(timers[entryId])
    }
  }, 1000)
}

async function download(entry) {
  err.value = ''
  try {
    const j = await api.forgeDownload(entry.id)
    jobs.value[entry.id] = j
    poll(entry.id, j.id)
  } catch (e) {
    err.value = e.message
  }
}

async function act(w, label, fn) {
  wfErr.value = ''
  busy.value = { ...busy.value, [w.id]: label }
  try {
    await fn(w)
    await loadWorkflows()
  } catch (e) {
    wfErr.value = e.message
  } finally {
    const next = { ...busy.value }
    delete next[w.id]
    busy.value = next
  }
}

const toggle = (w) =>
  act(w, w.status === 'active' ? '停用中…' : '启用中…', (x) =>
    api.workflowActivate(x.id, x.status !== 'active')
  )
const resample = (w) => act(w, '出样图中…', (x) => api.workflowSample(x.id))
// 导出 ComfyUI 界面格式（API 图不能直接拖进桌面端，见 docs/06）
const exportUi = (w) => {
  const a = document.createElement('a')
  a.href = api.workflowUiUrl(w.id)
  a.download = `${w.name}.json`
  a.click()
}
const openSample = (url) => window.open(url, '_blank')
const copyToProject = (w) =>
  act(w, '复制中…', (x) => api.workflowDuplicate(x.id, wb.project.id, `${x.name}-项目版`))
function remove(w) {
  if (confirmDelete.value !== w.id) {
    confirmDelete.value = w.id
    setTimeout(() => {
      if (confirmDelete.value === w.id) confirmDelete.value = 0
    }, 3000)
    return
  }
  confirmDelete.value = 0
  act(w, '删除中…', (x) => api.workflowDelete(x.id))
}

watch(
  () => wb.overlay,
  (v) => {
    if (v === 'forge') {
      loadWorkflows()
      loadModels()
    }
  },
  { immediate: true }
)
onBeforeUnmount(() => Object.values(timers).forEach(clearInterval))

const catalog = computed(() => probe.value?.catalog || [])
const hasProject = computed(() => !!wb.project?.id)
</script>

<template>
  <Overlay v-if="wb.overlay === 'forge'" width="680px" @close="wb.overlay = null">
    <div class="row spread">
      <div class="row">
        <h3 class="title">工坊</h3>
        <div class="caps">
          <button :class="{ on: tab === 'workflows' }" @click="tab = 'workflows'">工作流</button>
          <button :class="{ on: tab === 'models' }" @click="tab = 'models'">模型</button>
        </div>
      </div>
      <span
        v-if="probe"
        class="badge blue head"
        :title="`${probe.tier_label} · ${probe.device || '未知设备'}`"
      >{{ probe.tier_label }} · {{ probe.device || '未知设备' }}</span>
    </div>

    <!-- 工作流资产库 -->
    <template v-if="tab === 'workflows'">
      <p v-if="wfErr" class="err">{{ wfErr }}</p>
      <p v-if="!workflows.length" class="hint">还没有工作流资产（启动时会从 backend/workflows/*.json 导入）</p>
      <div v-else class="list">
        <div v-for="w in workflows" :key="w.id" class="item">
          <div class="row spread">
            <div class="row grow">
              <span class="dot" :class="{ on: w.status === 'active' }" />
              <span class="name">{{ w.name }}</span>
              <span class="badge" :class="w.scope === 'global' ? 'gray' : 'blue'">
                {{ w.scope === 'global' ? '全局' : '项目' }}
              </span>
              <span class="badge gray">{{ w.kind === 'shot' ? '镜头' : '角色' }} · {{ modeLabel[w.mode] || w.mode }}</span>
              <span v-if="w.status === 'active'" class="badge green">启用中</span>
            </div>
            <span class="ver">v{{ w.version }}</span>
          </div>
          <p class="hint">
            {{ w.model || '—' }} · {{ w.width }}×{{ w.height }} · {{ w.steps }} 步
            <template v-if="w.upscale_by"> · 放大 {{ w.upscale_by }}×</template>
          </p>
          <div class="row actions">
            <button :disabled="!!busy[w.id]" @click="toggle(w)">
              {{ busy[w.id] === '启用中…' || busy[w.id] === '停用中…' ? busy[w.id] : w.status === 'active' ? '停用' : '启用' }}
            </button>
            <button :disabled="!!busy[w.id]" @click="resample(w)">
              {{ busy[w.id] === '出样图中…' ? '出样图中…' : '重出样图' }}
            </button>
            <button v-if="w.sample_url" @click="openSample(w.sample_url)">看样图</button>
            <button @click="exportUi(w)">导出 ComfyUI</button>
            <button v-if="w.scope === 'global' && hasProject" :disabled="!!busy[w.id]" @click="copyToProject(w)">
              {{ busy[w.id] === '复制中…' ? '复制中…' : '复制到项目' }}
            </button>
            <button class="danger" :disabled="!!busy[w.id]" @click="remove(w)">
              {{ confirmDelete === w.id ? '确认删除' : '删除' }}
            </button>
          </div>
        </div>
      </div>
    </template>

    <!-- 模型 -->
    <template v-else>
      <p v-if="!probe && !err" class="hint">检测中…</p>
      <p v-else-if="err" class="err">{{ err }}</p>
      <div v-else class="list">
        <div v-for="e in catalog" :key="e.id" class="item">
          <div class="row grow">
            <div class="grow">
              <div class="row">
                <span class="name">{{ e.id }}</span>
                <span class="badge gray">{{ e.style }}</span>
                <span v-if="e.local" class="badge green">已就位</span>
              </div>
              <p class="hint">{{ e.note }}</p>
            </div>
            <template v-if="jobs[e.id]">
              <div class="job">
                <div class="progress-track">
                  <div
                    class="progress-fill"
                    :style="{ width: `${jobs[e.id].status === 'done' ? 100 : pct(jobs[e.id])}%` }"
                  />
                </div>
                <p class="hint">
                  <template v-if="jobs[e.id].status === 'running'">
                    {{ fmt(jobs[e.id].progress.done_bytes) }} / {{ fmt(jobs[e.id].progress.total_bytes) }}
                    <template v-if="jobs[e.id].progress.current"> · {{ jobs[e.id].progress.current }}</template>
                  </template>
                  <template v-else-if="jobs[e.id].status === 'done'">下载完成，ComfyUI 已识别</template>
                  <template v-else-if="jobs[e.id].status === 'error'">{{ jobs[e.id].error }}</template>
                  <template v-else>排队中…</template>
                </p>
              </div>
            </template>
            <button
              v-else-if="!e.local"
              class="primary"
              :disabled="jobs[e.id]?.status === 'running'"
              @click="download(e)"
            >
              下载
            </button>
          </div>
        </div>
        <p v-if="!catalog.length" class="hint">本档位暂无可下载模型</p>
      </div>
    </template>
  </Overlay>
</template>

<style scoped>
.title { font-size: 14px; white-space: nowrap; flex: none; }
.row { display: flex; align-items: center; gap: 8px; flex-wrap: nowrap; min-width: 0; }
.row.spread { justify-content: space-between; }
.grow { flex: 1; min-width: 0; }
.caps { display: flex; gap: 2px; background: var(--bg); border-radius: 8px; padding: 2px; flex: none; }
.caps button { border: none; background: transparent; font-size: 12px; padding: 3px 10px; border-radius: 6px; color: var(--text-2); cursor: pointer; white-space: nowrap; }
.caps button.on { background: var(--panel); color: var(--text); box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06); }
.head { max-width: 46%; overflow: hidden; text-overflow: ellipsis; flex: 0 1 auto; }
.list { display: flex; flex-direction: column; gap: 10px; }
.item { padding: 10px 12px; border: 0.5px solid var(--border); border-radius: 10px; display: flex; flex-direction: column; gap: 6px; }
.name { font-weight: 500; white-space: nowrap; }
.ver { font-size: 11px; color: var(--text-3); font-family: var(--mono); flex: none; white-space: nowrap; }
.dot { width: 7px; height: 7px; border-radius: 50%; background: var(--border); flex: none; }
.dot.on { background: var(--green, #2f9e44); }
.actions { flex-wrap: wrap; gap: 6px; }
.actions button { font-size: 12px; padding: 3px 10px; white-space: nowrap; }
.actions button.danger { color: var(--red); }
.job { width: 180px; flex: none; display: flex; flex-direction: column; gap: 5px; }
.err { color: var(--red); font-size: 12px; }
</style>
