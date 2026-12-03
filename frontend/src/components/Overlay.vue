<script setup>
// 通用遮罩弹层：点黑色遮罩或按 Esc 关闭（不做 × 按钮，用户明确要求）。
import { onBeforeUnmount, onMounted } from 'vue'

const emit = defineEmits(['close'])
defineProps({ width: { type: String, default: '520px' } })

function onKey(e) {
  if (e.key === 'Escape') emit('close')
}
onMounted(() => window.addEventListener('keydown', onKey))
onBeforeUnmount(() => window.removeEventListener('keydown', onKey))
</script>

<template>
  <Teleport to="body">
    <div class="ov-overlay" @click="emit('close')">
      <div class="ov-box card" :style="{ width }" @click.stop>
        <slot />
      </div>
    </div>
  </Teleport>
</template>

<style scoped>
.ov-overlay {
  position: fixed;
  inset: 0;
  background: rgba(12, 12, 14, 0.5);
  display: flex;
  align-items: center;
  justify-content: center;
  z-index: 90;
  cursor: pointer;
  padding: 24px;
}
.ov-box {
  cursor: default;
  padding: 18px 20px;
  max-width: 94vw;
  max-height: 86vh;
  overflow-y: auto;
  display: flex;
  flex-direction: column;
  gap: 14px;
}
</style>
