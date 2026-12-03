<script setup>
// 顶栏：返回 + 项目名 + 状态徽章 + 统计 + ComfyUI 在线灯 + 导出按钮
import { computed } from 'vue'
import { useRouter } from 'vue-router'
import { STATUS_LABEL, useWorkbench } from '../stores/workbench'

const emit = defineEmits(['export'])
defineProps({ exporting: Boolean })
const wb = useWorkbench()
const router = useRouter()

const tierLabel = computed(() => {
  const h = wb.comfy
  if (!h) return '检测中…'
  return h.online ? `ComfyUI 在线 · ${h.tier_label || h.tier || ''}` : 'ComfyUI 离线'
})
</script>

<template>
  <header class="top card">
    <button class="back" title="项目列表" @click="router.push('/')">‹</button>
    <div class="row">
      <h2>{{ wb.project?.name || '…' }}</h2>
      <span class="badge blue">{{ STATUS_LABEL[wb.project?.status] || wb.project?.status }}</span>
      <span class="hint">{{ wb.storyboard?.scene_count || 0 }} 场景 · {{ wb.shotTotal }} 镜 · 已出图 {{ wb.generatedCount }}</span>
    </div>
    <span class="row grow" />
    <span class="row">
      <span class="dot" :class="wb.comfyOnline ? 'on' : 'off'" />
      <span class="hint">{{ tierLabel }}</span>
    </span>
    <button @click="wb.overlay = 'forge'">工坊</button>
    <button @click="wb.overlay = 'settings'">设置</button>
    <button :disabled="exporting || !wb.shotTotal" @click="emit('export')">
      {{ exporting ? '打包中…' : '导出漫剧包 ↓' }}
    </button>
  </header>
</template>

<style scoped>
.top {
  margin: 10px 10px 0;
  padding: 9px 16px;
  display: flex;
  align-items: center;
  gap: 12px;
}
.row { display: flex; align-items: center; gap: 8px; }
.grow { flex: 1; }
.top h2 { font-size: 15px; }
.back {
  font-size: 16px;
  line-height: 1;
  padding: 3px 10px;
  border-radius: 8px;
  flex: none;
}
</style>
