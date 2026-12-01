/** Restrained, theme-native styling for the Memory workspace. */

export const CONTINUITY_STYLES = `
.ln-root {
  height: 100%;
  overflow-y: auto;
  background: var(--dsw-alias-bg-base);
  color: var(--dsw-alias-label-primary);
  font: inherit;
}
.ln-shell {
  box-sizing: border-box;
  width: 100%;
  max-width: 880px;
  padding: 24px clamp(16px, 4vw, 36px) 40px;
  margin-inline: auto;
  display: grid;
  gap: 18px;
}
.ln-header, .ln-row, .ln-row-between {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 12px;
  min-width: 0;
}
.ln-header, .ln-row-between { justify-content: space-between; }
.ln-title, .ln-card-title { margin: 0; font-weight: 600; overflow-wrap: anywhere; }
.ln-title { font-size: 20px; line-height: 1.35; }
.ln-card-title { font-size: 15px; line-height: 1.4; }
.ln-tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 20px;
  border-bottom: 1px solid var(--dsw-alias-border-l2);
}
.ln-tab {
  min-height: 36px;
  margin-bottom: -1px;
  padding: 5px 2px;
  border: 0;
  border-bottom: 2px solid transparent;
  background: transparent;
  color: var(--dsw-alias-label-secondary);
  font: inherit;
  font-size: 13px;
  cursor: pointer;
}
.ln-tab:hover, .ln-tab-active { color: var(--dsw-alias-label-primary); }
.ln-tab-active { border-bottom-color: var(--dsw-alias-brand-primary); font-weight: 600; }
.ln-stack, .ln-stack-tight, .ln-card { display: grid; gap: 14px; min-width: 0; }
.ln-stack-tight { gap: 6px; }
.ln-card {
  padding: clamp(14px, 3vw, 22px);
  border: 1px solid var(--dsw-alias-border-l2);
  border-radius: 10px;
  background: var(--dsw-alias-settings-card-fill, var(--dsw-alias-bg-layer-1));
}
.ln-section { display: grid; gap: 14px; min-width: 0; }
.ln-section:not(:first-child) {
  border-top: 1px solid var(--dsw-alias-border-l2);
  padding-top: 16px;
}
.ln-subheading { margin: 0; font-size: 13px; font-weight: 600; }
.ln-fieldset { border: 0; margin: 0; padding: 0; min-width: 0; }
.ln-fieldset > legend { padding: 0; margin-bottom: 8px; }
.ln-compact-field { max-width: 24rem; }
.ln-maint-row > .ln-stack-tight { flex: 1 1 20rem; }
.ln-grid-2, .ln-grid-3 { display: grid; gap: 12px; }
.ln-grid-2 { grid-template-columns: repeat(auto-fit, minmax(min(100%, 220px), 1fr)); }
.ln-grid-3 { grid-template-columns: repeat(auto-fit, minmax(min(100%, 168px), 1fr)); }
.ln-field { display: grid; gap: 5px; min-width: 0; }
.ln-time { max-width: 12rem; }
.ln-time input:disabled { opacity: 0.6; cursor: not-allowed; }
.ln-label, .ln-badge { color: var(--dsw-alias-label-secondary); font-size: 12px; }
.ln-card-desc { margin: 0; color: var(--dsw-alias-label-secondary); font-size: 13px; line-height: 1.5; overflow-wrap: anywhere; }
.ln-status { font-size: 14px; font-weight: 600; }
.ln-badge-warn { color: var(--dsw-alias-state-warn-primary); }
.ln-checkbox { display: flex; align-items: center; gap: 8px; min-height: 28px; font-size: 13px; cursor: pointer; }
.ln-checkbox input { margin: 0; accent-color: var(--dsw-alias-brand-primary); }
.ln-input, .ln-select {
  box-sizing: border-box;
  width: 100%;
  min-width: 0;
  min-height: 36px;
  padding: 7px 10px;
  border: 1px solid var(--dsw-alias-border-l2);
  border-radius: 8px;
  background: var(--dsw-alias-bg-base);
  color: var(--dsw-alias-label-primary);
  font: inherit;
  font-size: 13px;
}
.ln-input::placeholder { color: var(--dsw-alias-label-secondary); }
.ln-btn {
  min-height: 34px;
  padding: 6px 12px;
  border: 1px solid var(--dsw-alias-border-l2);
  border-radius: 8px;
  background: var(--dsw-alias-bg-layer-1);
  color: var(--dsw-alias-label-primary);
  font: inherit;
  font-size: 13px;
  font-weight: 500;
  cursor: pointer;
}
.ln-btn:hover:not(:disabled), .ln-btn[aria-pressed='true'] {
  background: var(--dsw-alias-interactive-bg-hover);
}
.ln-btn:disabled { opacity: 0.5; cursor: not-allowed; }
.ln-btn-quiet { background: transparent; border-color: transparent; color: var(--dsw-alias-label-secondary); }
.ln-btn-primary {
  background: var(--dsw-alias-button-primary-fill);
  color: var(--dsw-alias-label-primary-foreground);
  border-color: transparent;
}
.ln-btn-primary:hover:not(:disabled) { background: var(--dsw-alias-button-primary-hover); }
.ln-btn-danger { color: var(--dsw-alias-state-error-primary); background: transparent; }
.ln-root :is(button, input, select):focus-visible {
  outline: 2px solid var(--dsw-alias-brand-primary);
  outline-offset: 2px;
}
.ln-banner {
  padding: 10px 12px;
  border: 1px solid var(--dsw-alias-border-l2);
  border-radius: 8px;
  font-size: 13px;
  overflow-wrap: anywhere;
  display: flex;
  flex-wrap: wrap;
  gap: 6px 12px;
  align-items: center;
  justify-content: space-between;
}
.ln-banner-err { color: var(--dsw-alias-state-error-primary); }
.ln-banner-ok { color: var(--dsw-alias-label-secondary); }
.ln-pre, .ln-mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; overflow-wrap: anywhere; }
.ln-pre { margin: 0; white-space: pre-wrap; line-height: 1.55; }
.ln-error-box {
  display: grid;
  gap: 6px;
  padding: 10px 12px;
  border: 1px solid var(--dsw-alias-state-error-primary);
  border-radius: 8px;
  background: color-mix(in srgb, var(--dsw-alias-state-error-primary) 8%, transparent);
  color: var(--dsw-alias-state-error-primary);
  max-height: 220px;
  overflow-y: auto;
}
.ln-error-title { font-size: 12px; font-weight: 600; }
.ln-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.ln-chip {
  display: inline-block;
  padding: 4px 10px;
  border: 1px solid var(--dsw-alias-border-l2);
  border-radius: 8px;
  background: var(--dsw-alias-bg-layer-1);
  color: var(--dsw-alias-label-primary);
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 12px;
  max-width: 100%;
  overflow-wrap: anywhere;
}
`
