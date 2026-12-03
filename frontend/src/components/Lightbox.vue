<script setup>
// 图片灯箱预览：点击黑色遮罩或按 Esc 取消（刻意不做 × 按钮，用户明确要求）。
// 布局：宽屏图片在左、信息面板在右；窄窗口退化为上下。
import { computed, onBeforeUnmount, onMounted } from 'vue'
import { useWorkbench } from '../stores/workbench'

const wb = useWorkbench()

function onKey(e) {
  if (e.key === 'Escape') wb.closePreview()
}
onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => window.removeEventListener('keydown', onKey))

const p = computed(() => wb.preview)
const kindLabel = computed(() => (p.value?.kind === 'character' ? '角色图' : '镜头图'))
const meta = computed(() => p.value?.meta || {})
// meta.model 落库是决策快照子对象 {"loader": ..., "model_path": ...}（或旧数据字符串），展示层拆开
const modelInfo = computed(() => {
  const m = meta.value.model
  if (!m) return null
  if (typeof m === 'string') return { name: m, loader: null }
  return { name: m.model_path || m.model || null, loader: m.loader || null }
})
const rows = computed(() => [
  ['asset', p.value?.id],
  ['seed', p.value?.seed ?? '—'],
  ['模板', p.value?.template_name],
  ['尺寸', meta.value.width ? `${meta.value.width}×${meta.value.height}` : null],
  ['采样', meta.value.sampler ? `${meta.value.sampler} / ${meta.value.scheduler ?? ''} · ${meta.value.steps ?? '?'} 步 · cfg ${meta.value.cfg ?? '?'}` : null],
  ['模型', modelInfo.value?.name],
  ['加载器', modelInfo.value?.loader],
  ['时间', (p.value?.created_at || '').replace('T', ' ').slice(0, 19)],
])
</script>

<template>
  <Teleport to="body">
    <div v-if="p" class="lb-overlay" @click="wb.closePreview()">
      <div class="lb-box" @click.stop>
        <img :src="`/api/assets/${p.id}/file`" alt="" />
        <aside class="panel">
          <span class="badge blue">{{ kindLabel }} #{{ p.ref_id }}</span>
          <dl>
            <template v-for="[k, v] in rows" :key="k">
              <div v-if="v" class="kv">
                <dt>{{ k }}</dt>
                <dd>{{ v }}</dd>
              </div>
            </template>
          </dl>
          <div v-if="p.prompt" class="prompt-block">
            <p class="prompt">{{ p.prompt }}</p>
          </div>
        </aside>
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.lb-overlay {
  position: fixed;
  inset: 0;
  background: rgba(12, 12, 14, 0.78);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 100;
  cursor: zoom-out;
  padding: 24px;
}
.lb-box {
  display: flex;
  gap: 14px;
  align-items: stretch;
  max-width: 92vw;
  max-height: 88vh;
  cursor: default;
}
img {
  max-width: min(72vw, 860px);
  max-height: 88vh;
  border-radius: 12px;
  display: block;
  background: #fff;
  object-fit: contain;
}
.panel {
  width: 280px;
  flex: none;
  background: rgba(255, 255, 255, 0.95);
  border-radius: 12px;
  padding: 14px 16px;
  display: flex;
  flex-direction: column;
  gap: 10px;
  overflow-y: auto;
  align-self: center;
  max-height: 88vh;
}
dl { margin: 0; display: flex; flex-direction: column; gap: 6px; }
.kv { display: flex; gap: 10px; font-size: 12px; }
.kv dt { color: var(--text-3); flex: none; min-width: 46px; white-space: nowrap; }
.kv dd { margin: 0; color: var(--text); word-break: break-all; }
.prompt-block { display: flex; flex-direction: column; gap: 4px; min-height: 0; }
.prompt {
  font-family: var(--mono);
  font-size: 11px;
  line-height: 1.6;
  color: var(--text-2);
  word-break: break-all;
  overflow-y: auto;
  background: var(--bg);
  border-radius: 8px;
  padding: 8px 10px;
  max-height: 220px;
}

@media (max-width: 900px) {
  .lb-box { flex-direction: column; overflow-y: auto; }
  img { max-width: 88vw; }
  .panel { width: 88vw; max-height: none; }
}
</style>
