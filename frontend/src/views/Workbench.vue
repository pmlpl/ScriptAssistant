<script setup>
// 三栏工作台：对话创作（左）/ 剧本·分镜（中）/ 角色卡·资产（右）
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { exportPackage } from '../api/client'
import { useWorkbench } from '../stores/workbench'
import TopBar from '../components/TopBar.vue'
import ChatPane from '../components/ChatPane.vue'
import ScriptPane from '../components/ScriptPane.vue'
import AssetPane from '../components/AssetPane.vue'
import Lightbox from '../components/Lightbox.vue'
import SettingsModal from '../components/SettingsModal.vue'
import ForgePanel from '../components/ForgePanel.vue'

const props = defineProps({ id: { type: String, required: true } })
const wb = useWorkbench()
const exporting = ref(false)
const exportError = ref('')

onMounted(async () => {
  await Promise.all([wb.loadProject(props.id), wb.loadLLMSettings()])
  // 项目列表页「一键出图」入口
  if (new URLSearchParams(window.location.search).get('batch') === '1') {
    wb.startBatch('project')
  }
})
onBeforeUnmount(() => wb.stopAll())

async function doExport() {
  exporting.value = true
  exportError.value = ''
  try {
    await exportPackage(wb.projectId, wb.project?.name || 'project')
    wb.say('system', '漫剧包已导出下载', 'done')
    await wb.loadProjectSilently()
  } catch (e) {
    exportError.value = e.message
    wb.say('system', `导出失败：${e.message}`, 'error')
  } finally {
    exporting.value = false
  }
}
</script>

<template>
  <div class="wb">
    <TopBar @export="doExport" :exporting="exporting" />
    <main class="cols">
      <ChatPane />
      <ScriptPane />
      <AssetPane />
    </main>
    <Lightbox />
    <SettingsModal />
    <ForgePanel />
  </div>
</template>

<style scoped>
.wb { height: 100vh; display: flex; flex-direction: column; }
.cols {
  flex: 1;
  display: grid;
  grid-template-columns: 30% 1fr 30%;
  gap: 10px;
  padding: 10px;
  min-height: 0;
}
@media (max-width: 1100px) {
  .cols { grid-template-columns: 1fr; overflow: auto; }
}
</style>
