/**
 * Smart-Model-Swap — desktop UI for managing primary/secondary models and
 * SmartModelProvider: the inference engines it launches (llama.cpp managed;
 * Ollama, vLLM, LM Studio under construction) and a Launcher-style editor for
 * every model's launch parameters.
 *
 * Loaded by Hermes Desktop and by the Webapp (the browser UI `hermes` serves on
 * webapp.port, which replaces the old `hermes dashboard` tab and only loads
 * desktop plugins). Surfaces: a full page at /smart-model-swap with a sidebar
 * entry, Settings ▸ Plugins ▸ Smart-Model-Swap, a ⌘K command, a side pane and
 * a status-bar chip that opens the page.
 *
 * Installed as the desktop half of the package: Hermes copies it to
 * ~/.hermes/desktop-plugins/smart-model-swap/plugin.js. A package's desktop
 * half starts disabled: turn it on in Capabilities ▸ Plugins. Closing its side
 * pane also disables it (host rule for a plugin's only pane).
 * Reload with "Reload desktop plugins" (⌘K) or Capabilities ▸ Plugins ▸ Rescan.
 * Backend:  the plugin ships dashboard/plugin_api.py (mounted at
 *           /api/plugins/smart-model-swap/ by the gateway — hot-mount on
 *           first request, no restart).
 */
import {
  Badge,
  Button,
  Codicon,
  ConfirmDialog,
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  GlyphSpinner,
  Input,
  ListRow,
  SegmentedControl,
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
  StatusDot,
  Textarea,
  Tip,
  ToggleRow,
  cn,
  haptic,
  host,
  useI18n,
  useQuery
} from '@hermes/plugin-sdk'
import { jsx, jsxs } from 'react/jsx-runtime'
import { useEffect, useState } from 'react'

// --------------------------------------------------------------------------- i18n (es / en)

const I18N = {
  es: {
    // helpers
    timeJustNow: 'hace un momento',
    timeMinutesAgo: s => `hace ${s} min`,
    timeHoursAgo: n => `hace ${n} h`,
    paramTemperature: 'Temperatura',
    errNotANumber: 'no es un número',
    errMustBeInteger: 'debe ser entero',
    errOutOfRange: (min, max) => `fuera de ${min}–${max}`,
    // common
    save: 'Guardar',
    close: 'Cerrar',
    closeLower: 'cerrar',
    failed: 'falló',
    // engines
    engineSaved: label => `${label} guardado`,
    underConstruction: '🚧 En construcción',
    activeBadge: 'activo',
    activeEngineFlash: label => `Motor activo: ${label}`,
    activate: 'activar',
    port: 'Puerto',
    configureEngine: 'Configurar motor',
    online: 'en línea',
    modelCount: n => `${n} modelo(s)`,
    noResponse: 'sin respuesta',
    binaryNotFound: 'Binario no encontrado: configura la ruta del motor.',
    engineBinaryLabel: 'Binario (llama-server o su carpeta)',
    envLabel: 'Entorno (KEY=valor por línea)',
    commonArgsLabel: 'Args comunes (todos los modelos)',
    test: 'Probar',
    // model editor
    couldNotLoad: 'no se pudo cargar',
    loading: 'Cargando…',
    paramMustStartWithDash: "El parámetro debe empezar por '-' o '--'.",
    confirmDuplicateParam: key => `'${key}' ya está en la lista. ¿Añadirlo otra vez?`,
    backendRejected: 'el backend rechazó la acción',
    savedWithWarnings: w => `Guardado. ${w}`,
    modelSaved: n => `Modelo '${n}' guardado`,
    confirmImportReplace: 'Se reemplazarán GGUF, mmproj, entorno y parámetros. ¿Continuar?',
    importedParams: (n, notes) => `Importados ${n} parámetros. ${notes}`,
    copyNameDefault: n => `${n}-copia`,
    confirmDeleteModel: n => `¿Eliminar '${n}' del registro?`,
    modelDeleted: n => `Modelo '${n}' eliminado`,
    editModelTitle: n => `Editar · ${n}`,
    newModel: 'Nuevo modelo',
    confirmCloseUnsaved: 'Hay cambios sin guardar. ¿Cerrar?',
    name: 'Nombre',
    namePlaceholder: 'p. ej. Qwen3.5-9B_Q5',
    nameRulesTip: 'Letras (mayúsculas/minúsculas), dígitos y . _ - + ( ) [ ] , — sin espacios, / ni :',
    engine: 'Motor',
    mmprojOptional: 'mmproj (opcional)',
    role: 'Rol',
    minVramGb: 'VRAM mín. GB',
    timeoutSeconds: 'Timeout s',
    modelBinaryLabel: 'Binario para este modelo (vacío = el del motor)',
    paramsCount: n => `Parámetros (${n})`,
    importLine: 'importar línea o config',
    importPlaceholder: 'llama-server -m /ruta/modelo.gguf -c 32768 --temp 0.7 …',
    modelKeyLabel: 'Clave del modelo (LM Studio)',
    import: 'Importar',
    noOwnParams: 'Sin parámetros propios: solo los args comunes del motor.',
    ctxSharedHint: 'El contexto (-c / --ctx-size) es compartido: al guardar se aplica a todos los modelos del motor (Hermes usa un único contexto).',
    ctxWillApply: (ctx, names) => `Al guardar, el contexto ${ctx} se aplicará también a: ${names}.`,
    ctxWillInherit: ctx => `Sin -c: al guardar se usará el contexto compartido (${ctx}).`,
    ctxSharedBadge: 'compartido',
    switchValue: 'switch',
    removeParam: key => `Quitar ${key}`,
    valuePlaceholder: 'valor (vacío = switch)',
    add: 'Añadir',
    searchCatalog: suffix => `Buscar en el catálogo${suffix}…`,
    noResults: 'Sin resultados.',
    validate: 'Validar',
    reset: 'Restablecer',
    duplicate: 'Duplicar',
    delete: 'Eliminar',
    binaryAcceptsLine: suffix => `El binario acepta la línea${suffix}`,
    staticCheckLine: suffix => `Comprobación estática correcta${suffix}: el motor no tiene modo de solo validar, los flags se comprueban contra su ayuda`,
    rejected: err => `Rechazada: ${err}`,
    unrecognized: list => `No reconocidos: ${list}`,
    suggestions: s => `Sugerencias: ${s}`,
    apply: 'Aplicar',
    // model registry row
    primarySuffix: '  (primario)',
    secondarySuffix: '  (secundario)',
    editLaunchParams: 'Editar parámetros de arranque',
    // params + presets
    modelParams: 'Parámetros del modelo',
    unsaved: 'sin guardar',
    noModelsInRegistry: 'No hay modelos en el registro.',
    model: 'Modelo',
    loadedSuffix: n => `${n} (cargado)`,
    activePreset: 'Preset activo',
    presetActive: p => `Preset '${p}' activo.`,
    noPresetBase: 'Sin preset: parámetros base.',
    basePresetOption: 'Base (sin preset)',
    presetUpdated: p => `Preset '${p}' actualizado.`,
    baseParamsSaved: m => `Parámetros base de ${m} guardados.`,
    saveToPreset: p => `Guardar en '${p}'`,
    saveBase: 'Guardar base',
    discard: 'Descartar',
    confirmDeletePreset: (p, m) => `¿Eliminar el preset '${p}' de ${m}?`,
    presetDeleted: p => `Preset '${p}' eliminado.`,
    deletePreset: 'Eliminar preset',
    newPresetPlaceholder: 'nombre del nuevo preset',
    confirmOverwritePreset: p => `El preset '${p}' ya existe. ¿Sobrescribirlo?`,
    presetSavedActive: p => `Preset '${p}' guardado y activo.`,
    saveAsPreset: 'Guardar como preset',
    appliedNextLoad: 'Se aplican la próxima vez que se cargue el modelo',
    appliedNextLoadReload: '; para aplicarlos al que está cargado hay que recargarlo.',
    // SmartModelProvider
    providerInstalled: 'instalado',
    providerOutdated: 'desactualizado',
    providerFolderTaken: 'carpeta ocupada',
    providerNotInstalled: 'no instalado',
    providerForeign: p => `Ya existe ${p} y no lo creó este plugin; no se toca.`,
    providerExplain: 'Expone los modelos del registro como proveedor de Hermes, para elegirlos en /model con su contexto real.',
    providerInstalledMsg: 'SmartModelProvider instalado.',
    installProvider: 'Instalar SmartModelProvider',
    providerCreatesFolder: p => `Crea la carpeta ${p}. No funciona sin este plugin.`,
    providerHowTo:
      'Elígelo en /model → SmartModelProvider. Elegir ahí un modelo no lo carga; la lista llega a Hermes al reiniciar gateway o serve.',
    providerUpdatedMsg: 'SmartModelProvider actualizado.',
    update: 'Actualizar',
    confirmRemoveProvider: '¿Quitar SmartModelProvider?',
    providerRemovedMsg: 'SmartModelProvider quitado.',
    remove: 'Quitar',
    // main pane
    runnerDied: 'el runner murió a mitad del swap',
    lastSwapFailed: 'el último swap falló',
    backendResponse: 'respuesta del backend',
    dryRunOk: (m, gb) => `Dry-run OK: ${m} cabe (${gb} GB disponibles)`,
    dryRunFailed: detail => `Dry-run: ${detail}`,
    swapInProgress: 'hay un swap en curso',
    switchingToPrimary: p => `Cambiando al primario (${p})…`,
    switchingToSecondary: s => `Cambiando al secundario (${s})…`,
    slotsExchanged: 'Primario y secundario intercambiados',
    primary: 'Primario',
    secondary: 'Secundario',
    choosePlaceholder: '— elegir —',
    graceCutover: (s, target) => `corte en ${s}s → ${target}`,
    stateLabel: s => `estado: ${s}`,
    freeVram: v => `VRAM libre: ${v}`,
    engineLabel: l => `motor: ${l}`,
    serverLabel: s => `servidor: ${s}`,
    comfyOnGpu: gpus => `ComfyUI en GPU${gpus}`,
    switchAria: 'Cambiar entre el modelo primario y el secundario',
    backToPrimary: 'Volver al primario',
    switchToSecondary: 'Cambiar al secundario',
    testSwap: 'Probar swap',
    activeEngineWip: 'El motor activo está en construcción: el swap solo funciona con llama.cpp.',
    smpStartsEngine: 'SMP arranca el motor por su cuenta (sin systemd): solo necesita el motor descargado y su ruta.',
    modelsHeader: n => `Modelos (${n})`,
    addModel: 'modelo',
    runnerLog: 'Log del runner',
    noLogsYet: '(sin logs todavía)',
    // status chip
    swapFailed: 'swap falló',
    gpuJobUnloaded: 'LLM descargado por un trabajo de GPU',
    gpuJobShort: 'trabajo de GPU',
    gpuJobUnloadedNote: (job, min) => `Trabajo en curso${job ? ` (${job})` : ''}, ${min} min. Al terminar vuelve un modelo solo; no hagas swap mientras tanto.`,
    gpuJobRunningNote: (job, min) => `Trabajo de GPU en curso${job ? ` (${job})` : ''}, ${min} min. Al terminar sigue respondiendo el modelo cargado.`,
    gpuModeTitle: 'Durante un trabajo de GPU',
    gpuModeSaved: label => `Modo para trabajos de GPU: ${label}`,
    gpuModeNow: 'En este equipo, ahora:',
    automationTitle: 'Automatización',
    setAfterJob: 'Tras el trabajo responde',
    setAfterJobHint: 'El pequeño responde enseguida; el primario tarda en recargar.',
    setAfterSmall: 'Pequeño',
    setAfterPrimary: 'Primario',
    setIdle: 'Volver al primario tras inactividad',
    setIdleHint: 'Minutos sin actividad; 0 lo desactiva. Desde el próximo cambio de modelo.',
    setIdleUnit: 'min',
    setIdleBad: 'Número entero entre 0 y 720.',
    setRecover: 'Recuperación automática',
    setRecoverHint: 'Si un modelo falla al cargar o se cae, se carga otro que quepa.',
    setAutostart: 'Cargar el primario al iniciar',
    setAutostartHint: 'Al arrancar el gateway siempre se carga el primario, aunque haya quedado otro sirviendo.',
    setComfyFree: 'Liberar ComfyUI ocioso',
    setComfyFreeHint: 'Si toca volver al primario y no cabe porque un ComfyUI sin trabajo guarda modelos en VRAM, se le pide que los descargue (no se cierra).',
    watcherOn: (target, min) => "Vigilante activo sobre '" + target + "'" + (min > 0 ? '; el primario vuelve tras ' + min + ' min sin actividad.' : '.'),
    watcherOff: 'Sin vigilante: no hay vuelta automática al primario ni auto-recuperación ahora mismo.',
    holderNote: txt => 'Otro uso de la GPU: ' + txt,
    failureNote: (m, why, at) => "Fallo reciente de '" + m + "' (" + why + ', ' + at + '): no se reintenta solo durante 30 min.',
    setSaved: 'Ajuste guardado.',
    vramOf: (used, total) => `${used} / ${total}`,
    // load state
    loadingState: 'Cargando el estado de Smart-Model-Swap…',
    loadFailed: e => `No se pudo leer el backend del plugin: ${e}`,
    loadFailedHint:
      'Comprueba que smart-model-swap está en plugins.enabled de config.yaml y reinicia el gateway; las rutas /api/plugins/smart-model-swap/ se montan al arrancar.',
    staleData: e => `Datos sin actualizar (${e}).`,
    retry: 'Reintentar',
    // settings pages + page layout
    settingsGeneral: 'General',
    settingsGpu: 'Trabajos de GPU',
    settingsEngines: 'Motores',
    settingsModels: 'Modelos',
    settingsParams: 'Parámetros',
    settingsProvider: 'Proveedor',
    slotsTitle: 'Modelos en uso',
    primaryHint: 'Se carga al iniciar el gateway y vuelve tras la inactividad.',
    secondaryHint: 'El pequeño: respuestas rápidas y VRAM libre para trabajos de GPU.',
    activeEngineRow: 'Motor activo',
    activeEngineHint: 'El que SmartModelProvider arranca y gestiona.',
    primaryMissing: n =>
      `El primario '${n}' no está en el registro: no se cargará al iniciar. Elige otro primario o añade ese modelo.`,
    pickPrimary: 'Elegir primario',
    gpuModeRowHint: 'Lo aplica gpu_job.sh auto cuando llega un trabajo de alta carga en VRAM (ComfyUI, vídeo, 3D…).',
    statusTitle: 'Estado',
    switchTitle: 'Primario ⇄ secundario',
    configTitle: 'Configuración',
    configHint: 'Todo se ajusta en Ajustes → Plugins → Smart-Model-Swap.',
    openModelSwap: 'Abrir Model Swap',
    descriptionLabel: 'Descripción',
    confirm: 'Confirmar',
    cancel: 'Cancelar',
    duplicateTitle: n => `Duplicar '${n}'`,
    discardChanges: 'Descartar cambios',
    replace: 'Reemplazar',
    overwrite: 'Sobrescribir',
    addAgain: 'Añadir otra vez',
    agentSettings: 'Ajustes del agente',
    // registration
    navLabel: 'Model Swap',
    openPage: 'Smart-Model-Swap: abrir el panel',
    openTip: 'Abrir Smart-Model-Swap',
    restUnavailable: 'ctx.rest no disponible en esta version del SDK'
  },
  en: {
    // helpers
    timeJustNow: 'just now',
    timeMinutesAgo: s => `${s} min ago`,
    timeHoursAgo: n => `${n} h ago`,
    paramTemperature: 'Temperature',
    errNotANumber: 'not a number',
    errMustBeInteger: 'must be an integer',
    errOutOfRange: (min, max) => `out of range ${min}–${max}`,
    // common
    save: 'Save',
    close: 'Close',
    closeLower: 'close',
    failed: 'failed',
    // engines
    engineSaved: label => `${label} saved`,
    underConstruction: '🚧 Under construction',
    activeBadge: 'active',
    activeEngineFlash: label => `Active engine: ${label}`,
    activate: 'activate',
    port: 'Port',
    configureEngine: 'Configure engine',
    online: 'online',
    modelCount: n => `${n} model(s)`,
    noResponse: 'no response',
    binaryNotFound: 'Binary not found: set the engine path.',
    engineBinaryLabel: 'Binary (llama-server or its folder)',
    envLabel: 'Environment (KEY=value per line)',
    commonArgsLabel: 'Common args (all models)',
    test: 'Test',
    // model editor
    couldNotLoad: 'could not load',
    loading: 'Loading…',
    paramMustStartWithDash: "The parameter must start with '-' or '--'.",
    confirmDuplicateParam: key => `'${key}' is already in the list. Add it again?`,
    backendRejected: 'the backend rejected the action',
    savedWithWarnings: w => `Saved. ${w}`,
    modelSaved: n => `Model '${n}' saved`,
    confirmImportReplace: 'GGUF, mmproj, environment and parameters will be replaced. Continue?',
    importedParams: (n, notes) => `Imported ${n} parameters. ${notes}`,
    copyNameDefault: n => `${n}-copy`,
    confirmDeleteModel: n => `Delete '${n}' from the registry?`,
    modelDeleted: n => `Model '${n}' deleted`,
    editModelTitle: n => `Edit · ${n}`,
    newModel: 'New model',
    confirmCloseUnsaved: 'There are unsaved changes. Close?',
    name: 'Name',
    namePlaceholder: 'e.g. Qwen3.5-9B_Q5',
    nameRulesTip: 'Letters (upper/lower case), digits and . _ - + ( ) [ ] , — no spaces, / or :',
    engine: 'Engine',
    mmprojOptional: 'mmproj (optional)',
    role: 'Role',
    minVramGb: 'Min VRAM GB',
    timeoutSeconds: 'Timeout s',
    modelBinaryLabel: "Binary for this model (empty = the engine's)",
    paramsCount: n => `Parameters (${n})`,
    importLine: 'import line or config',
    importPlaceholder: 'llama-server -m /path/model.gguf -c 32768 --temp 0.7 …',
    modelKeyLabel: 'Model key (LM Studio)',
    import: 'Import',
    noOwnParams: "No model-specific parameters: only the engine's common args.",
    ctxSharedHint: 'The context (-c / --ctx-size) is shared: saving applies it to every model of the engine (Hermes uses a single context).',
    ctxWillApply: (ctx, names) => `On save, context ${ctx} will also be applied to: ${names}.`,
    ctxWillInherit: ctx => `No -c: on save the shared context (${ctx}) will be used.`,
    ctxSharedBadge: 'shared',
    switchValue: 'switch',
    removeParam: key => `Remove ${key}`,
    valuePlaceholder: 'value (empty = switch)',
    add: 'Add',
    searchCatalog: suffix => `Search the catalog${suffix}…`,
    noResults: 'No results.',
    validate: 'Validate',
    reset: 'Reset',
    duplicate: 'Duplicate',
    delete: 'Delete',
    binaryAcceptsLine: suffix => `The binary accepts the command line${suffix}`,
    staticCheckLine: suffix => `Static check passed${suffix}: the engine has no parse-only mode, flags are checked against its help`,
    rejected: err => `Rejected: ${err}`,
    unrecognized: list => `Unrecognized: ${list}`,
    suggestions: s => `Suggestions: ${s}`,
    apply: 'Apply',
    // model registry row
    primarySuffix: '  (primary)',
    secondarySuffix: '  (secondary)',
    editLaunchParams: 'Edit launch parameters',
    // params + presets
    modelParams: 'Model parameters',
    unsaved: 'unsaved',
    noModelsInRegistry: 'No models in the registry.',
    model: 'Model',
    loadedSuffix: n => `${n} (loaded)`,
    activePreset: 'Active preset',
    presetActive: p => `Preset '${p}' active.`,
    noPresetBase: 'No preset: base parameters.',
    basePresetOption: 'Base (no preset)',
    presetUpdated: p => `Preset '${p}' updated.`,
    baseParamsSaved: m => `Base parameters for ${m} saved.`,
    saveToPreset: p => `Save to '${p}'`,
    saveBase: 'Save base',
    discard: 'Discard',
    confirmDeletePreset: (p, m) => `Delete preset '${p}' from ${m}?`,
    presetDeleted: p => `Preset '${p}' deleted.`,
    deletePreset: 'Delete preset',
    newPresetPlaceholder: 'new preset name',
    confirmOverwritePreset: p => `Preset '${p}' already exists. Overwrite it?`,
    presetSavedActive: p => `Preset '${p}' saved and active.`,
    saveAsPreset: 'Save as preset',
    appliedNextLoad: 'Applied the next time the model is loaded',
    appliedNextLoadReload: '; to apply them to the loaded model, reload it.',
    // SmartModelProvider
    providerInstalled: 'installed',
    providerOutdated: 'outdated',
    providerFolderTaken: 'folder in use',
    providerNotInstalled: 'not installed',
    providerForeign: p => `${p} already exists and was not created by this plugin; left untouched.`,
    providerExplain: 'Exposes the registry models as a Hermes provider, so you can pick them in /model with their real context.',
    providerInstalledMsg: 'SmartModelProvider installed.',
    installProvider: 'Install SmartModelProvider',
    providerCreatesFolder: p => `Creates the folder ${p}. It does not work without this plugin.`,
    providerHowTo:
      'Pick it in /model → SmartModelProvider. Picking a model there does not load it; the list reaches Hermes when gateway or serve restarts.',
    providerUpdatedMsg: 'SmartModelProvider updated.',
    update: 'Update',
    confirmRemoveProvider: 'Remove SmartModelProvider?',
    providerRemovedMsg: 'SmartModelProvider removed.',
    remove: 'Remove',
    // main pane
    runnerDied: 'the runner died mid-swap',
    lastSwapFailed: 'the last swap failed',
    backendResponse: 'backend response',
    dryRunOk: (m, gb) => `Dry-run OK: ${m} fits (${gb} GB available)`,
    dryRunFailed: detail => `Dry-run: ${detail}`,
    swapInProgress: 'a swap is in progress',
    switchingToPrimary: p => `Switching to primary (${p})…`,
    switchingToSecondary: s => `Switching to secondary (${s})…`,
    slotsExchanged: 'Primary and secondary swapped',
    primary: 'Primary',
    secondary: 'Secondary',
    choosePlaceholder: '— choose —',
    graceCutover: (s, target) => `cutover in ${s}s → ${target}`,
    stateLabel: s => `state: ${s}`,
    freeVram: v => `Free VRAM: ${v}`,
    engineLabel: l => `engine: ${l}`,
    serverLabel: s => `server: ${s}`,
    comfyOnGpu: gpus => `ComfyUI on GPU${gpus}`,
    switchAria: 'Switch between the primary and secondary model',
    backToPrimary: 'Back to primary',
    switchToSecondary: 'Switch to secondary',
    testSwap: 'Test swap',
    activeEngineWip: 'The active engine is under construction: swap only works with llama.cpp.',
    smpStartsEngine: 'SMP starts the engine on its own (no systemd): it only needs the engine downloaded and its path.',
    modelsHeader: n => `Models (${n})`,
    addModel: 'model',
    runnerLog: 'Runner log',
    noLogsYet: '(no logs yet)',
    // status chip
    swapFailed: 'swap failed',
    gpuJobUnloaded: 'LLM unloaded for a GPU job',
    gpuJobShort: 'GPU job',
    gpuJobUnloadedNote: (job, min) => `Job running${job ? ` (${job})` : ''}, ${min} min. A model comes back by itself when it ends; do not swap meanwhile.`,
    gpuJobRunningNote: (job, min) => `GPU job running${job ? ` (${job})` : ''}, ${min} min. The loaded model keeps answering when it ends.`,
    gpuModeTitle: 'During a GPU job',
    gpuModeSaved: label => `GPU job mode: ${label}`,
    gpuModeNow: 'On this machine, now:',
    automationTitle: 'Automation',
    setAfterJob: 'After the job, answer with',
    setAfterJobHint: 'The small one answers right away; the primary takes time to reload.',
    setAfterSmall: 'Small',
    setAfterPrimary: 'Primary',
    setIdle: 'Back to the primary when idle',
    setIdleHint: 'Idle minutes; 0 disables it. From the next model change.',
    setIdleUnit: 'min',
    setIdleBad: 'Whole number between 0 and 720.',
    setRecover: 'Auto-recover',
    setRecoverHint: 'If a model fails to load or dies, another one that fits is loaded.',
    setAutostart: 'Load the primary at start-up',
    setAutostartHint: 'When the gateway starts the primary is always loaded, even if another model was left serving.',
    setComfyFree: 'Free an idle ComfyUI',
    setComfyFreeHint: 'When the primary is due back but does not fit because an idle ComfyUI keeps models in VRAM, it is asked to unload them (it keeps running).',
    watcherOn: (target, min) => "Watcher active on '" + target + "'" + (min > 0 ? '; the primary returns after ' + min + ' idle min.' : '.'),
    watcherOff: 'No watcher: no automatic return to the primary and no auto-recover right now.',
    holderNote: txt => 'Other GPU user: ' + txt,
    failureNote: (m, why, at) => "Recent failure of '" + m + "' (" + why + ', ' + at + '): not retried automatically for 30 min.',
    setSaved: 'Setting saved.',
    vramOf: (used, total) => `${used} / ${total}`,
    // load state
    loadingState: 'Loading the Smart-Model-Swap state…',
    loadFailed: e => `Could not reach the plugin backend: ${e}`,
    loadFailedHint:
      'Check that smart-model-swap is in plugins.enabled in config.yaml and restart the gateway; the /api/plugins/smart-model-swap/ routes are mounted at start-up.',
    staleData: e => `Data not refreshed (${e}).`,
    retry: 'Retry',
    // settings pages + page layout
    settingsGeneral: 'General',
    settingsGpu: 'GPU jobs',
    settingsEngines: 'Engines',
    settingsModels: 'Models',
    settingsParams: 'Parameters',
    settingsProvider: 'Provider',
    slotsTitle: 'Models in use',
    primaryHint: 'Loaded when the gateway starts and brought back after idle time.',
    secondaryHint: 'The small one: quick replies and free VRAM for GPU jobs.',
    activeEngineRow: 'Active engine',
    activeEngineHint: 'The one SmartModelProvider starts and manages.',
    primaryMissing: n =>
      `The primary '${n}' is not in the registry: it will not load at start-up. Pick another primary or add that model.`,
    pickPrimary: 'Pick a primary',
    gpuModeRowHint: 'Applied by gpu_job.sh auto when a VRAM-heavy job arrives (ComfyUI, video, 3D…).',
    statusTitle: 'Status',
    switchTitle: 'Primary ⇄ secondary',
    configTitle: 'Configuration',
    configHint: 'Everything is set in Settings → Plugins → Smart-Model-Swap.',
    openModelSwap: 'Open Model Swap',
    descriptionLabel: 'Description',
    confirm: 'Confirm',
    cancel: 'Cancel',
    duplicateTitle: n => `Duplicate '${n}'`,
    discardChanges: 'Discard changes',
    replace: 'Replace',
    overwrite: 'Overwrite',
    addAgain: 'Add again',
    agentSettings: 'Agent settings',
    // registration
    navLabel: 'Model Swap',
    openPage: 'Smart-Model-Swap: open the panel',
    openTip: 'Open Smart-Model-Swap',
    restUnavailable: 'ctx.rest is not available in this SDK version'
  }
}

let LANG = 'es'
const langOf = loc => (/^es([-_]|$)/i.test(String(loc || '')) ? 'es' : 'en')
function t(key, ...args) {
  const d = I18N[LANG] || I18N.es
  let v = d[key]
  if (v === undefined) v = I18N.es[key]
  if (v === undefined) return key
  return typeof v === 'function' ? v(...args) : v
}
const withLang = path => path + (path.includes('?') ? '&' : '?') + 'lang=' + LANG

const ID = 'smart-model-swap'
const API = '/api/plugins/smart-model-swap'
// Full-page route (sidebar entry, ⌘K command and status chip all open it).
const PAGE_PATH = '/smart-model-swap'
function openPage() {
  try {
    host.navigate(PAGE_PATH)
  } catch (e) {
    /* host unavailable during hot reload */
  }
}

// --------------------------------------------------------------------------- helpers

function stateTone(state) {
  if (isBusy(state)) return 'warn'
  if (state === 'failed') return 'bad'
  if (state === 'idle') return 'muted'
  return 'good'
}

// grace/swapping/restoring all mean "do not touch" (M8)
function isBusy(state) {
  return state === 'swapping' || state === 'grace' || state === 'restoring' || state === 'starting'
}

function freeGb(v) {
  if (v == null) return '?'
  const g = v / 1024
  return g >= 1 ? `${g.toFixed(1)} GB` : `${Math.max(0, Math.round(v))} MB`
}

function timeAgo(ts) {
  if (!ts) return ''
  // accept epoch-seconds or ISO-8601 (state.json stores ISO strings)
  const secs =
    typeof ts === 'number' ? ts : Date.parse(ts) / 1000
  if (!isFinite(secs)) return ''
  const s = Math.max(0, Math.floor((Date.now() / 1000 - secs) / 60))
  if (s < 1) return t('timeJustNow')
  if (s < 60) return t('timeMinutesAgo', s)
  const h = Math.floor(s / 60)
  return t('timeHoursAgo', h)
}

const PARAM_LABELS = {
  temperature: () => t('paramTemperature'),
  top_p: 'Top P',
  top_k: 'Top K',
  min_p: 'Min P',
  presence_penalty: 'Presence',
  repeat_penalty: 'Repeat'
}

function paramError(spec, raw) {
  const text = String(raw == null ? '' : raw).trim().replace(',', '.')
  const n = Number(text)
  if (text === '' || !isFinite(n)) return t('errNotANumber')
  if (spec.integer && Math.floor(n) !== n) return t('errMustBeInteger')
  if (n < spec.min || n > spec.max) return t('errOutOfRange', spec.min, spec.max)
  return null
}

// --------------------------------------------------------------------------- tiny element helper

// h(type, props, ...children) over the automatic JSX runtime (key lifted out of props).
function h(type, props, ...children) {
  const { key, ...rest } = props || {}
  const kids = children.filter(c => c !== undefined)
  if (kids.length > 1) return jsxs(type, { ...rest, children: kids }, key)
  return jsx(type, kids.length ? { ...rest, children: kids[0] } : rest, key)
}

// The Desktop app ships precompiled CSS: a Tailwind class the app itself never
// uses does nothing in a plugin. Anything outside its set goes inline.
// `--ui-warning` is not defined by every theme: fall back the way core does
// (a theme colour, never a fixed hex that fails contrast on light themes).
const WARN = { color: 'var(--ui-warning, var(--ui-text-secondary))' }
const BAD_BORDER = { borderColor: 'var(--dt-destructive)' }

const LABEL = 'text-xs text-(--ui-text-tertiary)'
const MONO = 'font-mono text-[11px]'

// --------------------------------------------------------------------------- SDK control adapters

// Radix Select refuses '' as an item value: map it to a sentinel and back.
const NONE = '__none'
function Pick({ value, onChange, options, placeholder, disabled, label, className, style }) {
  const v = value == null || value === '' ? NONE : String(value)
  const known = options.some(o => String(o.value === '' ? NONE : o.value) === v)
  return jsxs(Select, {
    value: known ? v : NONE,
    disabled,
    onValueChange: next => onChange(next === NONE ? '' : next),
    children: [
      jsx(
        SelectTrigger,
        {
          size: 'sm',
          'aria-label': label,
          className,
          style,
          children: jsx(SelectValue, { placeholder: placeholder || t('choosePlaceholder') })
        },
        'tr'
      ),
      jsx(
        SelectContent,
        {
          children: [
            known ? null : jsx(SelectItem, { value: NONE, disabled: true, children: placeholder || t('choosePlaceholder') }, NONE),
            ...options.map(o => {
              const ov = o.value === '' ? NONE : String(o.value)
              return jsx(SelectItem, { value: ov, disabled: !!o.disabled, children: o.label }, ov)
            })
          ]
        },
        'ct'
      )
    ]
  })
}

// ConfirmDialog as a promise: `if (await ask({...})) …`. Render `confirmEl`.
function useConfirm() {
  const [req, setReq] = useState(null)
  const ask = opts => new Promise(resolve => setReq({ ...opts, resolve }))
  const done = ok => {
    if (req) req.resolve(ok)
    setReq(null)
  }
  const el = req
    ? jsx(ConfirmDialog, {
        open: true,
        title: req.title,
        description: req.description,
        confirmLabel: req.confirmLabel || t('confirm'),
        cancelLabel: t('cancel'),
        destructive: !!req.destructive,
        dismissOnConfirm: true,
        onConfirm: () => done(true),
        onClose: () => done(false)
      })
    : null
  return [el, ask]
}

// A one-field dialog (the copy name when duplicating a model).
function useNamePrompt() {
  const [req, setReq] = useState(null)
  const ask = opts => new Promise(resolve => setReq({ ...opts, value: opts.value || '', resolve }))
  const finish = value => {
    if (req) req.resolve(value)
    setReq(null)
  }
  const el = req
    ? jsx(Dialog, {
        open: true,
        onOpenChange: open => (open ? null : finish(null)),
        children: jsxs(DialogContent, {
          children: [
            jsx(DialogHeader, { children: jsx(DialogTitle, { children: req.title }) }, 'hd'),
            jsx(
              Input,
              {
                autoFocus: true,
                'aria-label': req.title,
                className: MONO,
                value: req.value,
                maxLength: 64,
                onChange: e => setReq({ ...req, value: e.target.value }),
                onKeyDown: e => (e.key === 'Enter' && req.value.trim() ? finish(req.value.trim()) : null)
              },
              'in'
            ),
            jsxs(
              DialogFooter,
              {
                children: [
                  jsx(Button, { variant: 'ghost', size: 'sm', onClick: () => finish(null), children: t('cancel') }, 'c'),
                  jsx(
                    Button,
                    { size: 'sm', disabled: !req.value.trim(), onClick: () => finish(req.value.trim()), children: req.confirmLabel },
                    'ok'
                  )
                ]
              },
              'ft'
            )
          ]
        })
      })
    : null
  return [el, ask]
}

// A titled block; the layout lives in inline styles because the app's CSS is
// precompiled (arbitrary or responsive Tailwind classes would do nothing).
function Card({ title, action, children, style }) {
  return jsxs('section', {
    className: 'flex min-w-0 flex-col gap-2 rounded-[6px] border border-(--ui-stroke-secondary) p-3',
    style,
    children: [
      title || action
        ? jsxs(
            'div',
            {
              className: 'flex items-center gap-2',
              children: [
                title ? jsx('h3', { className: 'text-xs font-medium uppercase tracking-wide text-(--ui-text-tertiary)', children: title }, 't') : null,
                action ? jsx('div', { className: 'ml-auto flex items-center gap-1.5', children: action }, 'a') : null
              ]
            },
            'hd'
          )
        : null,
      ...[].concat(children)
    ]
  })
}

// Result line of the last action, announced to screen readers.
function Notice({ msg }) {
  return jsx('div', {
    role: 'status',
    'aria-live': 'polite',
    className: cn('min-h-4 text-xs', msg && msg.kind === 'bad' ? 'text-destructive' : 'text-(--ui-text-tertiary)'),
    style: msg && msg.kind === 'warn' ? WARN : undefined,
    children: msg ? msg.text : ''
  })
}

// Same quoting the backend tokenizer (smp/cmdline.py) understands.
function quoteArg(s) {
  s = String(s)
  if (s !== '' && /^[A-Za-z0-9_\-.,:/=+@%]+$/.test(s)) return s
  return '"' + s.replace(/"/g, '\\"') + '"'
}
const joinArgs = list => (list || []).map(quoteArg).join(' ')
const envToText = env =>
  Object.keys(env || {})
    .map(k => `${k}=${env[k]}`)
    .join('\n')
let rowSeq = 0
function mkRow(key, value) {
  rowSeq += 1
  return { id: `r${rowSeq}`, key, value }
}
const withIds = rows => (rows || []).map(r => mkRow(r.key, r.value == null ? null : String(r.value)))
const plainRows = rows => rows.map(r => ({ key: r.key.trim(), value: r.value == null ? null : String(r.value) }))

function Field({ label, children }) {
  return h('label', { className: 'flex min-w-0 flex-col gap-0.5' }, h('span', { className: LABEL }, label), children)
}

// --------------------------------------------------------------------------- engines (SmartModelProvider)

function EngineRow({ e, health, onCall, flash }) {
  const wip = e.status === 'wip'
  const [f, setF] = useState(null)
  const [pending, setPending] = useState(false)
  const [version, setVersion] = useState(null)
  const up = !!(health && health.up)
  const n = (health && health.models && health.models.length) || 0
  const set = k => ev => {
    const v = ev.target.value
    setF(o => ({ ...o, [k]: v }))
  }

  function open() {
    setF({
      bin: e.bin || '',
      host: e.host || '127.0.0.1',
      port: String(e.port || ''),
      env: envToText(e.env),
      common: joinArgs(e.common_args)
    })
  }
  function save() {
    const body = { engine: e.id, host: f.host.trim(), port: parseInt(f.port, 10) || null }
    if (!wip) Object.assign(body, { bin: f.bin.trim(), env: f.env, common_args: f.common })
    setPending(true)
    onCall('/engines/update', body)
      .then(r => {
        if (r && r.ok) {
          setF(null)
          const w = r.warnings || []
          flash(w.length ? 'warn' : 'ok', w.length ? w.join(' · ') : t('engineSaved', e.label))
        }
      })
      .finally(() => setPending(false))
  }
  function test() {
    setPending(true)
    setVersion(null)
    onCall('/engines/test', { engine: e.id, bin: f ? f.bin.trim() : '' }, null, true)
      .then(r => setVersion(r && r.ok ? { ok: true, text: r.version } : { ok: false, text: (r && r.error) || t('failed') }))
      .finally(() => setPending(false))
  }

  return h(
    'div',
    {
      className: cn(
        'flex flex-col gap-1 rounded-[4px] border px-2 py-1.5 text-xs',
        e.active ? 'border-(--ui-accent) bg-(--ui-accent)/10' : 'border-(--ui-stroke-secondary)',
        wip && 'border-dashed opacity-70'
      )
    },
    h(
      'div',
      { className: 'flex items-center gap-1.5' },
      h(StatusDot, { tone: up ? 'good' : wip ? 'muted' : 'bad', className: 'size-2' }),
      h('span', { className: 'min-w-0 flex-1 truncate font-medium' }, e.label),
      wip
        ? h(Badge, { variant: 'muted', style: WARN, className: 'px-1 text-[10px]' }, t('underConstruction'))
        : e.active
          ? h(Badge, { variant: 'muted', className: 'px-1 text-[10px]' }, t('activeBadge'))
          : h(
              'button',
              {
                type: 'button',
                className: 'text-xs text-(--ui-text-tertiary) underline hover:text-foreground',
                onClick: () => onCall('/engines/select', { engine: e.id }).then(r => r && r.ok && flash('ok', t('activeEngineFlash', e.label)))
              },
              t('activate')
            ),
      h(
        'button',
        {
          type: 'button',
          title: wip ? t('port') : t('configureEngine'),
          onClick: () => (f ? setF(null) : open()),
          className: 'rounded p-0.5 text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground'
        },
        jsx(Codicon, { name: 'gear', size: 13 })
      )
    ),
    h(
      'div',
      { className: 'truncate text-[10px] text-(--ui-text-tertiary)', title: e.bin || '' },
      `${e.host}:${e.port}${up ? ` · ${t('online')}${n ? ` · ${t('modelCount', n)}` : ''}` : ` · ${t('noResponse')}`}`
    ),
    !wip && e.bin_ok === false
      ? h('div', { className: 'text-xs text-destructive' }, t('binaryNotFound'))
      : null,
    f
      ? h(
          'div',
          { className: 'flex flex-col gap-1.5 pt-1' },
          !wip
            ? h(
                Field,
                { label: t('engineBinaryLabel') },
                h(Input, { size: 'sm', className: MONO, value: f.bin, onChange: set('bin') })
              )
            : null,
          h(
            'div',
            { className: 'flex gap-1.5' },
            h(Field, { label: 'Host' }, h(Input, { size: 'sm', value: f.host, onChange: set('host') })),
            h(
              Field,
              { label: t('port') },
              h(Input, {
                size: 'sm',
                value: f.port,
                onChange: ev => {
                  const v = ev.target.value.replace(/[^0-9]/g, '')
                  setF(o => ({ ...o, port: v }))
                }
              })
            )
          ),
          !wip
            ? h(
                Field,
                { label: t('envLabel') },
                h(Textarea, { rows: 2, className: MONO, value: f.env, onChange: set('env'), placeholder: 'CUDA_VISIBLE_DEVICES=0,1' })
              )
            : null,
          !wip
            ? h(
                Field,
                { label: t('commonArgsLabel') },
                h(Textarea, { rows: 3, className: MONO, value: f.common, onChange: set('common') })
              )
            : null,
          version ? h('div', { className: cn('text-xs break-all', version.ok ? 'text-(--ui-accent)' : 'text-destructive') }, version.text) : null,
          h(
            'div',
            { className: 'flex gap-1.5' },
            h(Button, { size: 'sm', disabled: pending, onClick: save }, t('save')),
            !wip ? h(Button, { variant: 'outline', size: 'sm', disabled: pending, onClick: test }, t('test')) : null,
            h(Button, { variant: 'ghost', size: 'sm', onClick: () => setF(null) }, '×')
          )
        )
      : null
  )
}

// --------------------------------------------------------------------------- model editor (Launcher-style)

const EMPTY_DRAFT = {
  name: '', original_name: null, engine: 'llamacpp', gguf: '', model_key: '', mmproj: '', bin: '', env: '',
  role: '', description: '', min_free_vram_gb: '8', load_timeout_s: '240'
}
const draftFrom = m => ({
  name: m.name, original_name: m.name, engine: m.engine || 'llamacpp', gguf: m.gguf || '', model_key: m.model_key || '', mmproj: m.mmproj || '',
  bin: m.bin || '', env: envToText(m.env), role: m.role || '', description: m.description || '',
  min_free_vram_gb: String(m.min_free_vram_gb ?? ''), load_timeout_s: String(m.load_timeout_s ?? '')
})
const bodyOf = (d, rows) => ({
  name: d.name.trim(), original_name: d.original_name, engine: d.engine, gguf: d.gguf.trim(), model_key: (d.model_key || '').trim(), mmproj: d.mmproj.trim(),
  bin: d.bin.trim(), env: d.env, rows: plainRows(rows), role: d.role.trim(), description: d.description.trim(),
  min_free_vram_gb: parseFloat(String(d.min_free_vram_gb).replace(',', '.')) || 0,
  load_timeout_s: parseInt(d.load_timeout_s, 10) || 240
})
const sigOf = (d, rows) => JSON.stringify(bodyOf(d, rows))
// Context flags of every engine (tools.CTX_FLAGS): -c / --ctx-size, Basalt's --max-context.
const CTX_KEYS = ['-c', '--ctx-size', '--max-context']

function ModelEditor({ name, engines, primary, models, rest, onCall, onClose, onSelect, flash }) {
  const [d, setD] = useState(null)
  const [rows, setRows] = useState([])
  const [base, setBase] = useState('')
  const [catalog, setCatalog] = useState(null)
  const [preview, setPreview] = useState(null)
  const [pending, setPending] = useState(false)
  const [msg, setMsg] = useState(null)
  const [q, setQ] = useState('')
  const [manual, setManual] = useState({ key: '', value: '' })
  const [importText, setImportText] = useState(null)
  const [confirmEl, ask] = useConfirm()
  const [promptEl, askName] = useNamePrompt()

  function load(n) {
    setMsg(null)
    setPreview(null)
    if (!n) {
      const dd = { ...EMPTY_DRAFT }
      setD(dd)
      setRows([])
      setBase(sigOf(dd, []))
      return
    }
    rest(`/models/detail?name=${encodeURIComponent(n)}`)
      .then(r => {
        if (!r || r.ok === false) return setMsg({ kind: 'bad', text: (r && r.error) || t('couldNotLoad') })
        const dd = draftFrom(r.model)
        const rr = withIds(r.rows)
        setD(dd)
        setRows(rr)
        setBase(sigOf(dd, rr))
        setPreview(r)
      })
      .catch(e => setMsg({ kind: 'bad', text: String((e && e.message) || e) }))
  }
  useEffect(() => load(name), [name])
  const engineId = d ? d.engine : 'llamacpp'
  const engInfo = (engines || []).find(e => e.id === engineId) || {}
  const keyed = engInfo.file_based === false
  const form = engInfo.form || {} // engine-specific labels and hints (Basalt)
  const [keys, setKeys] = useState([])
  useEffect(() => {
    if (!keyed) return
    rest(`/engines/models?engine=${encodeURIComponent(engineId)}`)
      .then(r => setKeys(r && r.ok ? r.models || [] : []))
      .catch(() => setKeys([]))
  }, [keyed, engineId])
  useEffect(() => {
    rest(`/params/catalog?engine=${encodeURIComponent(engineId)}${name ? `&model=${encodeURIComponent(name)}` : ''}`)
      .then(c => setCatalog(c && c.ok ? c : null))
      .catch(() => setCatalog(null))
  }, [name, engineId])

  if (!d) return h('div', { className: LABEL }, msg ? msg.text : t('loading'))

  const dirty = sigOf(d, rows) !== base
  const byPrefix = {}
  ;((catalog && catalog.groups) || []).forEach(g => (g.parameters || []).forEach(p => (byPrefix[p.prefix] = p)))
  const have = {}
  rows.forEach(r => (have[r.key] = true))
  const set = k => e => {
    const v = e.target.value
    setD(o => ({ ...o, [k]: v }))
  }
  const setRow = (id, patch) => setRows(rs => rs.map(r => (r.id === id ? { ...r, ...patch } : r)))
  const removeRow = id => setRows(rs => rs.filter(r => r.id !== id))

  async function addParam(key, value) {
    key = String(key || '').trim()
    if (!/^-/.test(key)) {
      setMsg({ kind: 'bad', text: t('paramMustStartWithDash') })
      return false
    }
    if (have[key] && !(await ask({ title: t('confirmDuplicateParam', key), confirmLabel: t('addAgain') }))) return false
    setRows(rs => rs.concat([mkRow(key, value)]))
    setMsg(null)
    return true
  }
  function run(path, body, after) {
    setPending(true)
    setMsg(null)
    return onCall(path, body, null, true)
      .then(r => {
        if (!r || r.ok === false) {
          setMsg({ kind: 'bad', text: (r && r.error) || t('backendRejected') })
          return r
        }
        return after(r)
      })
      .finally(() => setPending(false))
  }
  const save = () =>
    run('/models', bodyOf(d, rows), r => {
      const w = r.warnings || []
      const notes = r.notes || []
      flash(
        w.length ? 'warn' : 'ok',
        w.length
          ? t('savedWithWarnings', [...w, ...notes].join(' · '))
          : t('modelSaved', r.name) + (notes.length ? ` · ${notes.join(' · ')}` : '')
      )
      if (name !== r.name) onSelect(r.name)
      else load(r.name)
    })
  const doPreview = () => run('/models/preview', bodyOf(d, rows), r => setPreview(r))
  const doImport = () =>
    run('/models/parse_cmd', { cmdline: importText || '', engine: d.engine, name: d.name }, async r => {
      if (rows.length && !(await ask({ title: t('confirmImportReplace'), confirmLabel: t('replace') }))) return
      setD(o => ({
        ...o,
        // a Basalt config switches the engine and brings the model's alias as the name
        engine: r.engine || o.engine,
        name: o.name.trim() ? o.name : r.name || o.name,
        gguf: r.gguf || o.gguf,
        mmproj: r.mmproj || '',
        bin: r.bin || o.bin,
        env: Object.keys(r.env || {}).length ? envToText(r.env) : o.env
      }))
      setRows(withIds(r.rows))
      setImportText(null)
      setMsg({ kind: 'ok', text: t('importedParams', r.rows.length, (r.notes || []).join(' · ')) })
    })
  const doDuplicate = async () => {
    const n = await askName({ title: t('duplicateTitle', name), value: t('copyNameDefault', name), confirmLabel: t('duplicate') })
    if (n) run('/models/duplicate', { name, new_name: n }, r => onSelect(r.name))
  }
  const doDelete = async () => {
    if (await ask({ title: t('confirmDeleteModel', name), confirmLabel: t('delete'), destructive: true }))
      run('/models/delete', { name }, () => {
        flash('ok', t('modelDeleted', name))
        onClose()
      })
  }
  const doClose = async () => {
    if (!dirty || (await ask({ title: t('confirmCloseUnsaved'), confirmLabel: t('discardChanges'), destructive: true }))) onClose()
  }

  const needle = q.trim().toLowerCase()
  const hits = []
  if (needle)
    ((catalog && catalog.groups) || []).forEach(g =>
      (g.parameters || []).forEach(p => {
        if (hits.length < 40 && `${p.prefix} ${p.name} ${p.description || ''}`.toLowerCase().includes(needle)) hits.push(p)
      })
    )
  const pv = preview
  // Shared context: what saving this draft does to the other models' -c.
  const ctxEffect = (() => {
    const engine = d.engine || 'llamacpp'
    const others = (models || []).filter(m => m.name !== name && m.name !== d.name && (m.engine || 'llamacpp') === engine)
    const ctxRow = rows.find(r => CTX_KEYS.includes(r.key))
    const draftCtx = ctxRow ? String(ctxRow.value ?? '').trim() : ''
    if (draftCtx) {
      const hit = others.filter(m => String(m.ctx ?? '') !== draftCtx).map(m => m.name)
      return hit.length ? t('ctxWillApply', draftCtx, hit.join(', ')) : null
    }
    const shared = (others.find(m => m.name === primary && m.ctx) || others.find(m => m.ctx) || {}).ctx
    return shared ? t('ctxWillInherit', shared) : null
  })()

  return h(
    'div',
    {
      className: 'flex flex-col gap-1.5 rounded-[4px] border p-2 text-xs',
      style: { borderColor: 'color-mix(in srgb, var(--ui-accent) 60%, transparent)' }
    },
    h(
      'div',
      { className: 'flex items-center gap-1.5' },
      h('span', { className: 'flex-1 font-medium' }, (name ? t('editModelTitle', name) : t('newModel')) + (dirty ? ' ●' : '')),
      h(
        'button',
        {
          type: 'button',
          title: t('close'),
          className: 'rounded p-0.5 text-(--ui-text-tertiary) hover:text-foreground',
          'aria-label': t('close'),
          onClick: doClose
        },
        jsx(Codicon, { name: 'close', size: 12 })
      )
    ),
    h(
      'div',
      { className: 'flex gap-1.5' },
      h(Field, { label: t('name') }, h(Input, { size: 'sm', value: d.name, onChange: set('name'), maxLength: 64, placeholder: t('namePlaceholder'), title: t('nameRulesTip') })),
      h(
        Field,
        { label: t('engine') },
        h(Pick, {
          label: t('engine'),
          value: d.engine,
          onChange: v => setD(o => ({ ...o, engine: v })),
          options: (engines || []).map(e => ({ value: e.id, disabled: e.status === 'wip', label: e.label + (e.status === 'wip' ? ' 🚧' : '') }))
        })
      )
    ),
    keyed
      ? h(
          Field,
          { label: t('modelKeyLabel') },
          h(Input, { size: 'sm', className: MONO, value: d.model_key || '', onChange: set('model_key'), list: 'sms-model-keys' }),
          h('datalist', { id: 'sms-model-keys' }, keys.map(k => jsx('option', { value: k.key }, k.key)))
        )
      : undefined,
    form.hint ? h('div', { className: LABEL }, form.hint) : null,
    keyed
      ? undefined
      : h(
          Field,
          { label: form.file_label || 'GGUF' },
          h(Input, { size: 'sm', className: MONO, value: d.gguf, onChange: set('gguf'), placeholder: form.file_placeholder || '' })
        ),
    keyed || form.mmproj === false
      ? undefined
      : h(Field, { label: t('mmprojOptional') }, h(Input, { size: 'sm', className: MONO, value: d.mmproj, onChange: set('mmproj') })),
    h(
      'div',
      { className: 'flex gap-1.5' },
      h(Field, { label: t('role') }, h(Input, { size: 'sm', value: d.role, onChange: set('role') })),
      h(Field, { label: t('minVramGb') }, h(Input, { size: 'sm', value: d.min_free_vram_gb, onChange: set('min_free_vram_gb') })),
      h(Field, { label: t('timeoutSeconds') }, h(Input, { size: 'sm', value: d.load_timeout_s, onChange: set('load_timeout_s') }))
    ),
    h(Field, { label: t('descriptionLabel') }, h(Input, { size: 'sm', value: d.description, onChange: set('description'), maxLength: 200 })),
    h(
      Field,
      { label: t('modelBinaryLabel') },
      h(Input, { size: 'sm', className: MONO, value: d.bin, onChange: set('bin'), placeholder: form.bin_placeholder || '' })
    ),
    h(
      Field,
      { label: t('envLabel') },
      h(Textarea, { rows: 2, className: MONO, value: d.env, onChange: set('env'), placeholder: form.env_placeholder || 'MTMD_BACKEND_DEVICE=cuda1' })
    ),
    h(
      'div',
      { className: 'flex items-center gap-1.5 pt-1' },
      h('span', { className: 'flex-1 text-[11px] font-medium' }, t('paramsCount', rows.length)),
      h(
        'button',
        {
          type: 'button',
          className: 'text-xs text-(--ui-text-tertiary) underline hover:text-foreground',
          onClick: () => setImportText(importText == null ? '' : null)
        },
        importText == null ? t('importLine') : t('closeLower')
      )
    ),
    importText != null
      ? h(
          'div',
          { className: 'flex flex-col gap-1' },
          h(Textarea, {
            rows: 3,
            className: MONO,
            value: importText,
            onChange: e => setImportText(e.target.value),
            placeholder: form.import_placeholder || t('importPlaceholder')
          }),
          h('div', null, h(Button, { size: 'sm', disabled: pending || !importText.trim(), onClick: doImport }, t('import')))
        )
      : null,
    h(
      'div',
      { className: 'flex max-h-72 flex-col gap-1 overflow-y-auto' },
      rows.length === 0 ? h('div', { className: LABEL }, t('noOwnParams')) : null,
      h('div', { className: LABEL }, form.ctx_hint || t('ctxSharedHint')),
      ctxEffect ? h('div', { style: WARN, className: 'text-xs' }, ctxEffect) : null,
      rows.map(r => {
        const info = byPrefix[r.key]
        const bad = pv && (pv.unsupported || []).includes(r.key)
        let valueEl
        if (r.value == null) valueEl = h('span', { className: cn(LABEL, 'flex-1') }, t('switchValue'))
        else if (info && info.type === 'select' && (info.options || []).length) {
          const opts = info.options.includes(r.value) || r.value === '' ? info.options : [r.value, ...info.options]
          valueEl = h(Pick, {
            label: r.key,
            className: 'min-w-0 flex-1',
            value: r.value,
            onChange: v => setRow(r.id, { value: v }),
            options: opts.filter(o => o !== '').map(o => ({ value: o, label: o }))
          })
        } else
          valueEl = h(Input, {
            size: 'sm',
            className: cn(MONO, 'flex-1'),
            value: r.value,
            onChange: e => setRow(r.id, { value: e.target.value })
          })
        return h(
          'div',
          { key: r.id, className: 'flex items-center gap-1', title: info ? `${info.name} — ${info.description || ''}` : '' },
          h(Input, {
            size: 'sm',
            className: cn(MONO, 'shrink-0'),
            style: { width: '38%', ...(bad ? BAD_BORDER : null) },
            value: r.key,
            onChange: e => setRow(r.id, { key: e.target.value })
          }),
          valueEl,
          CTX_KEYS.includes(r.key)
            ? h('span', { className: cn(LABEL, 'shrink-0'), title: form.ctx_hint || t('ctxSharedHint') }, t('ctxSharedBadge'))
            : null,
          h(
            'button',
            { type: 'button', title: t('removeParam', r.key), className: 'shrink-0 rounded p-0.5 text-(--ui-text-tertiary) hover:text-destructive', onClick: () => removeRow(r.id) },
            jsx(Codicon, { name: 'close', size: 11 })
          )
        )
      })
    ),
    h(
      'div',
      { className: 'flex items-center gap-1' },
      h(Input, {
        size: 'sm',
        className: cn(MONO, 'shrink-0'),
        style: { width: '38%' },
        placeholder: '--flag',
        value: manual.key,
        onChange: e => setManual({ ...manual, key: e.target.value })
      }),
      h(Input, {
        size: 'sm',
        className: cn(MONO, 'flex-1'),
        placeholder: t('valuePlaceholder'),
        value: manual.value,
        onChange: e => setManual({ ...manual, value: e.target.value })
      }),
      h(
        'button',
        {
          type: 'button',
          title: t('add'),
          disabled: !manual.key.trim(),
          className: 'shrink-0 rounded p-0.5 text-(--ui-text-tertiary) hover:text-foreground disabled:opacity-40',
          onClick: () =>
            addParam(manual.key, manual.value.trim() === '' ? null : manual.value.trim()).then(ok => ok && setManual({ key: '', value: '' }))
        },
        jsx(Codicon, { name: 'add', size: 12 })
      )
    ),
    h(Input, {
      size: 'sm',
      placeholder: t('searchCatalog', catalog ? ` (${catalog.count})` : ''),
      value: q,
      onChange: e => setQ(e.target.value)
    }),
    hits.length
      ? h(
          'div',
          { className: 'flex max-h-56 flex-col gap-0.5 overflow-y-auto rounded-[3px] border border-(--ui-stroke-secondary) p-1' },
          hits.map(p =>
            h(
              'button',
              {
                key: p.prefix,
                type: 'button',
                title: p.description || '',
                className: cn(
                  'flex flex-col items-start rounded px-1 py-0.5 text-left hover:bg-(--chrome-action-hover)',
                  (p.status === 'removed' || p.status === 'unknown') && 'opacity-50'
                ),
                onClick: () =>
                  addParam(
                    p.prefix,
                    p.type === 'checkbox' ? null : p.type === 'select' ? String(p.default || (p.options || [])[0] || '') : String(p.default ?? '')
                  )
              },
              h('span', { className: MONO }, `${p.prefix}${have[p.prefix] ? ' ✓' : ''}`),
              h('span', { className: cn(LABEL, 'line-clamp-2') }, `${p.name} — ${p.description || ''}`)
            )
          )
        )
      : needle
        ? h('div', { className: LABEL }, t('noResults'))
        : null,
    h(
      'div',
      { className: 'flex flex-wrap items-center gap-1.5 pt-1' },
      h(Button, { size: 'sm', disabled: pending || !dirty, onClick: save }, t('save')),
      h(Button, { variant: 'outline', size: 'sm', disabled: pending, onClick: doPreview }, t('validate')),
      h(Button, { variant: 'ghost', size: 'sm', disabled: pending || !dirty, onClick: () => load(name) }, t('reset')),
      name ? h(Button, { variant: 'ghost', size: 'sm', disabled: pending, onClick: doDuplicate }, t('duplicate')) : null,
      name && name !== primary
        ? h(Button, { variant: 'ghost', size: 'sm', className: 'text-destructive', disabled: pending, onClick: doDelete }, t('delete'))
        : null
    ),
    h(Notice, { msg }),
    pv && pv.ok !== false
      ? h(
          'div',
          { className: 'flex flex-col gap-1' },
          h(
            'div',
            { className: 'flex items-center gap-1.5 text-xs' },
            h(StatusDot, { tone: pv.validate && pv.validate.ok ? 'good' : 'bad', className: 'size-2' }),
            h(
              'span',
              { className: 'text-(--ui-text-tertiary)' },
              pv.validate && pv.validate.ok
                ? t(pv.static_validate ? 'staticCheckLine' : 'binaryAcceptsLine', pv.build ? ` (${pv.build})` : '')
                : t('rejected', (pv.validate && pv.validate.error) || '?')
            )
          ),
          (pv.unsupported || []).length
            ? h('div', { style: WARN, className: 'text-xs' }, t('unrecognized', pv.unsupported.join(', ')))
            : null,
          (pv.fix_notes || []).length
            ? h(
                'div',
                { style: WARN, className: 'flex flex-col gap-1 text-xs' },
                t('suggestions', pv.fix_notes.join(' · ')),
                pv.fixed_rows
                  ? h('div', null, h(Button, { variant: 'outline', size: 'sm', onClick: () => setRows(withIds(pv.fixed_rows)) }, t('apply')))
                  : null
              )
            : null,
          h(
            'pre',
            { className: 'max-h-32 overflow-y-auto rounded-[3px] border border-(--ui-stroke-secondary) p-1.5 font-mono text-[10px] break-all whitespace-pre-wrap' },
            pv.cmdline || ''
          )
        )
      : null,
    confirmEl,
    promptEl
  )
}

// --------------------------------------------------------------------------- model registry row

function ModelRow({ m, isPrimary, isSecondary, editing, onEdit }) {
  return h(
    'div',
    {
      className: cn(
        'flex items-center gap-2 rounded-[3px] px-1 py-1 text-xs hover:bg-(--chrome-action-hover)',
        editing && 'bg-(--ui-accent)/10'
      )
    },
    h(StatusDot, { tone: m.exists ? 'good' : 'warn', className: 'size-2' }),
    h('span', { className: 'min-w-0 flex-1 truncate font-medium', title: m.gguf }, m.name + (isPrimary ? t('primarySuffix') : isSecondary ? t('secondarySuffix') : '')),
    m.role ? h(Badge, { variant: 'muted', className: 'px-1 text-[10px]' }, m.role) : null,
    m.min_free_vram_gb ? h('span', { className: 'shrink-0 text-(--ui-text-tertiary)' }, `${m.min_free_vram_gb} GB`) : null,
    h(
      'button',
      { type: 'button', title: t('editLaunchParams'), onClick: () => onEdit(m.name), className: 'shrink-0 rounded p-0.5 text-(--ui-text-tertiary) hover:text-foreground' },
      jsx(Codicon, { name: 'edit', size: 12 })
    )
  )
}

// --------------------------------------------------------------------------- model parameters + presets

// Sampling params of one model + its presets. Values are applied when the
// model is next loaded: base args, overridden by the active preset.
function ParamsEditor({ models, specs, current, primary, onCall, alwaysOpen }) {
  const [open, setOpen] = useState(!!alwaysOpen)
  const [picked, setPicked] = useState('')
  const [edit, setEdit] = useState(null) // {key, vals}: unsaved edits for one model+preset
  const [name, setName] = useState('')
  const [pending, setPending] = useState(false)
  const [note, setNote] = useState(null)
  const [confirmEl, ask] = useConfirm()

  if (!open) {
    return jsx(Button, {
      variant: 'outline',
      size: 'sm',
      onClick: () => setOpen(true),
      children: jsxs('span', {
        children: [jsx(Codicon, { name: 'settings', size: 12 }), ' ' + t('modelParams')]
      })
    })
  }

  const model =
    picked && models.some(m => m.name === picked)
      ? picked
      : models.some(m => m.name === current)
        ? current
        : primary || (models[0] && models[0].name) || ''
  const entry = models.find(m => m.name === model) || null
  const preset = (entry && entry.active_preset) || ''
  const key = `${model}|${preset}`
  const saved = (entry && entry.params) || {}
  const vals = edit && edit.key === key ? edit.vals : saved
  const dirty = specs.some(sp => String(vals[sp.key]) !== String(saved[sp.key]))
  const invalid = specs.some(sp => paramError(sp, vals[sp.key]))
  const presetNames = Object.keys((entry && entry.presets) || {})
  const newName = name.trim()

  function send(path, body, okText) {
    setPending(true)
    setNote(null)
    return onCall(path, body)
      .then(r => {
        if (r && r.ok) {
          setEdit(null)
          setNote(okText)
        }
        return r
      })
      .finally(() => setPending(false))
  }

  return jsxs('div', {
    className: 'flex flex-col gap-1.5 rounded-[4px] border border-(--ui-stroke-secondary) p-2 text-xs',
    children: [
      jsxs('div', {
        className: 'flex items-center gap-1.5',
        children: [
          jsx(Codicon, { name: 'settings', size: 13 }),
          jsx('span', { className: 'font-medium', children: t('modelParams') }),
          pending
            ? jsx(GlyphSpinner, { className: 'ml-auto text-[10px]' })
            : dirty
              ? jsx('span', { className: 'ml-auto text-xs text-(--ui-text-tertiary)', children: t('unsaved') })
              : null
        ]
      }),
      !entry
        ? jsx('div', { className: 'text-(--ui-text-tertiary)', children: t('noModelsInRegistry') })
        : jsxs('div', {
            className: 'flex flex-col gap-1.5',
            children: [
              jsxs('div', {
                className: 'grid grid-cols-2 gap-1.5',
                children: [
                  jsxs('label', {
                    className: 'flex min-w-0 flex-col gap-0.5',
                    children: [
                      jsx('span', { className: LABEL, children: t('model') }),
                      jsx(Pick, {
                        label: t('model'),
                        value: model,
                        disabled: pending,
                        onChange: v => {
                          setPicked(v)
                          setEdit(null)
                          setNote(null)
                        },
                        options: models.map(m => ({ value: m.name, label: m.name === current ? t('loadedSuffix', m.name) : m.name }))
                      })
                    ]
                  }),
                  jsxs('label', {
                    className: 'flex min-w-0 flex-col gap-0.5',
                    children: [
                      jsx('span', { className: LABEL, children: t('activePreset') }),
                      jsx(Pick, {
                        label: t('activePreset'),
                        value: preset,
                        disabled: pending,
                        onChange: p =>
                          send('/params/preset/select', { model, preset: p }, p ? t('presetActive', p) : t('noPresetBase')),
                        options: [{ value: '', label: t('basePresetOption') }, ...presetNames.map(p => ({ value: p, label: p }))]
                      })
                    ]
                  })
                ]
              }),
              jsx('div', {
                className: 'grid grid-cols-2 gap-1.5',
                children: specs.map(sp => {
                  const err = paramError(sp, vals[sp.key])
                  return jsxs(
                    'label',
                    {
                      className: 'flex min-w-0 flex-col gap-0.5',
                      title: `${sp.flag} · ${sp.min}–${sp.max}`,
                      children: [
                        jsx('span', {
                          className: LABEL,
                          children: (typeof PARAM_LABELS[sp.key] === 'function' ? PARAM_LABELS[sp.key]() : PARAM_LABELS[sp.key]) || sp.key
                        }),
                        jsx(Input, {
                          size: 'sm',
                          type: 'number',
                          inputMode: 'decimal',
                          min: sp.min,
                          max: sp.max,
                          step: sp.integer ? 1 : 0.05,
                          value: vals[sp.key] == null ? '' : vals[sp.key],
                          disabled: pending,
                          'aria-invalid': err ? 'true' : 'false',
                          onChange: e => {
                            setEdit({ key, vals: { ...vals, [sp.key]: e.target.value } })
                            setNote(null)
                          },
                          className: MONO
                        }),
                        err ? jsx('span', { className: 'text-xs text-destructive', children: err }) : null
                      ]
                    },
                    sp.key
                  )
                })
              }),
              jsxs('div', {
                className: 'flex flex-wrap items-center gap-1.5',
                children: [
                  jsx(Button, {
                    size: 'sm',
                    disabled: pending || !dirty || invalid,
                    onClick: () =>
                      send(
                        '/params/save',
                        { model, params: vals, preset },
                        preset ? t('presetUpdated', preset) : t('baseParamsSaved', model)
                      ),
                    children: preset ? t('saveToPreset', preset) : t('saveBase')
                  }),
                  dirty
                    ? jsx(Button, {
                        variant: 'ghost',
                        size: 'sm',
                        disabled: pending,
                        onClick: () => {
                          setEdit(null)
                          setNote(null)
                        },
                        children: t('discard')
                      })
                    : null,
                  preset
                    ? jsx(Button, {
                        variant: 'ghost',
                        size: 'sm',
                        className: 'text-destructive',
                        disabled: pending,
                        onClick: async () => {
                          if (await ask({ title: t('confirmDeletePreset', preset, model), confirmLabel: t('deletePreset'), destructive: true }))
                            send('/params/preset/delete', { model, preset }, t('presetDeleted', preset))
                        },
                        children: t('deletePreset')
                      })
                    : null
                ]
              }),
              jsxs('div', {
                className: 'flex items-center gap-1.5',
                children: [
                  jsx(Input, {
                    size: 'sm',
                    value: name,
                    maxLength: 40,
                    disabled: pending,
                    'aria-label': t('newPresetPlaceholder'),
                    onChange: e => setName(e.target.value),
                    placeholder: t('newPresetPlaceholder'),
                    className: 'flex-1'
                  }),
                  jsx(Button, {
                    size: 'sm',
                    variant: 'outline',
                    disabled: pending || !newName || invalid,
                    onClick: async () => {
                      if (
                        presetNames.includes(newName) &&
                        !(await ask({ title: t('confirmOverwritePreset', newName), confirmLabel: t('overwrite') }))
                      )
                        return
                      send(
                        '/params/save',
                        { model, params: vals, preset: newName },
                        t('presetSavedActive', newName)
                      ).then(r => {
                        if (r && r.ok) setName('')
                      })
                    },
                    children: t('saveAsPreset')
                  })
                ]
              }),
              jsx('div', {
                className: LABEL,
                children:
                  t('appliedNextLoad') +
                  (model === current ? t('appliedNextLoadReload') : '.')
              }),
              jsx(Notice, { msg: note ? { kind: 'ok', text: note } : null })
            ]
          }),
      confirmEl,
      alwaysOpen
        ? null
        : jsx('div', {
            children: jsx(Button, { variant: 'ghost', size: 'sm', onClick: () => setOpen(false), children: t('close') })
          })
    ]
  })
}

// Watcher, other GPU users and recent failures, one muted line each.
function sysNotes(status, settings) {
  const out = []
  const w = status.watcher
  if (w && (w.target || w.pid)) out.push(t('watcherOn', w.target || '?', w.minutes ?? (settings || {}).idle_restore_min))
  else if (status.llm && status.llm.up) out.push(t('watcherOff'))
  for (const x of status.gpu_holders || []) out.push(t('holderNote', x))
  for (const f of status.failures || []) out.push(t('failureNote', f.model, f.why, String(f.at || '').slice(11, 16)))
  return out
}

// --------------------------------------------------------------------------- SmartModelProvider

// The model-provider half of this plugin. Only written to disk when the user
// asks for it here (or with `hermes sms provider install`).
function ProviderCard({ provider, onCall }) {
  const [pending, setPending] = useState(false)
  const [note, setNote] = useState(null)
  const [confirmEl, ask] = useConfirm()
  const pv = provider || {}
  const models = pv.models || []

  function send(path, okText) {
    setPending(true)
    setNote(null)
    return onCall(path, {})
      .then(r => {
        if (r && r.ok) setNote(okText)
      })
      .finally(() => setPending(false))
  }
  const muted = LABEL

  return jsxs('div', {
    className: 'flex flex-col gap-1.5 rounded-[4px] border border-(--ui-stroke-secondary) p-2 text-xs',
    children: [
      jsxs('div', {
        className: 'flex items-center gap-1.5',
        children: [
          jsx(StatusDot, {
            tone: pv.installed ? (pv.in_sync ? 'good' : 'warn') : 'muted',
            className: 'size-2'
          }),
          jsx('span', { className: 'font-medium', children: 'SmartModelProvider' }),
          jsx('span', {
            className: cn('ml-auto', muted),
            children: pv.installed
              ? pv.in_sync
                ? t('providerInstalled')
                : t('providerOutdated')
              : pv.foreign
                ? t('providerFolderTaken')
                : t('providerNotInstalled')
          })
        ]
      }),
      pv.error ? jsx('div', { className: 'text-xs text-destructive', children: pv.error }) : null,
      pv.foreign
        ? jsx('div', {
            style: WARN, className: 'text-xs',
            children: t('providerForeign', pv.path)
          })
        : null,
      !pv.installed && !pv.foreign
        ? jsxs('div', {
            className: 'flex flex-col gap-1.5',
            children: [
              jsx('div', {
                className: muted,
                children:
                  t('providerExplain')
              }),
              jsx('div', {
                children: jsx(Button, {
                  size: 'sm',
                  disabled: pending,
                  onClick: () => send('/provider/install', t('providerInstalledMsg')),
                  children: t('installProvider')
                })
              }),
              jsx('div', {
                className: cn(muted, 'break-all'),
                children: t('providerCreatesFolder', pv.path || 'plugins/model-providers/smart-model-provider')
              })
            ]
          })
        : null,
      pv.installed
        ? jsxs('div', {
            className: 'flex flex-col gap-1.5',
            children: [
              jsx('div', {
                className: 'flex flex-wrap gap-1',
                children: models.map(m =>
                  jsx(
                    Badge,
                    {
                      variant: 'muted',
                      className: 'px-1 text-[10px]',
                      children: m.ctx ? `${m.name} · ${Math.round(m.ctx / 1024)}k` : m.name
                    },
                    m.name
                  )
                )
              }),
              jsx('div', {
                className: muted,
                children:
                  t('providerHowTo')
              }),
              jsxs('div', {
                className: 'flex items-center gap-1.5',
                children: [
                  !pv.in_sync
                    ? jsx(Button, {
                        size: 'sm',
                        disabled: pending,
                        onClick: () => send('/provider/install', t('providerUpdatedMsg')),
                        children: t('update')
                      })
                    : null,
                  jsx(Button, {
                    variant: 'ghost',
                    size: 'sm',
                    className: 'text-destructive',
                    disabled: pending,
                    onClick: async () => {
                      if (await ask({ title: t('confirmRemoveProvider'), confirmLabel: t('remove'), destructive: true }))
                        send('/provider/remove', t('providerRemovedMsg'))
                    },
                    children: t('remove')
                  })
                ]
              })
            ]
          })
        : null,
      jsx(Notice, { msg: note ? { kind: 'ok', text: note } : null }),
      confirmEl
    ]
  })
}

// --------------------------------------------------------------------------- shared data + actions

// One query for every surface (same key = one request); polls every second
// while a swap is in flight (grace countdown, live log), every 5 s otherwise.
// `refetchInterval` receives the data (React Query v4) or the query (v5).
function useSmsState(rest) {
  return useQuery({
    queryKey: ['sms', 'state'],
    queryFn: () => rest('/state'),
    refetchInterval: arg => {
      const d = arg && arg.queryKey ? arg.state && arg.state.data : arg
      const st = d && d.status && d.status.swap && d.status.swap.state
      return isBusy(st || 'idle') ? 1000 : 5000
    },
    retry: 1
  })
}

// Backend calls with haptics, error toasts and a short-lived result line.
function useSmsActions(rest, query) {
  const [busy, setBusy] = useState(null)
  const [msg, setMsg] = useState(null)
  useEffect(() => {
    if (!msg) return undefined
    const timer = setTimeout(() => setMsg(null), 12000)
    return () => clearTimeout(timer)
  }, [msg])
  function notify(kind, title, message) {
    try {
      host.notify({ kind, title, message })
    } catch (e) {
      /* host unavailable during hot reload */
    }
  }
  const flash = (kind, text) => setMsg({ kind, text })
  async function call(path, body, busyKey, quiet) {
    if (busyKey) setBusy(busyKey)
    haptic('selection')
    try {
      const r = await rest(path, body ? { method: 'POST', body } : undefined)
      if (!r || r.ok === false) {
        if (!quiet) notify('error', 'Smart-Model-Swap', (r && r.error) || t('backendResponse'))
        haptic('error')
        return r
      }
      haptic('crisp')
      return r
    } catch (e) {
      haptic('error')
      notify('error', 'Smart-Model-Swap', errText(e))
      return null
    } finally {
      if (busyKey) setBusy(null)
      query.refetch()
    }
  }
  return { busy, msg, flash, call }
}

const errText = e => String((e && e.message) || e || '?')

// Everything the surfaces read from one /state answer.
function derive(data) {
  const status = data.status || {}
  const swap = status.swap || {}
  const cfg = data.config || {}
  const slots = (data.ui && data.ui.slots) || {}
  const engines = data.engines || []
  const models = data.models || []
  const activeEngine = engines.find(e => e.active) || {}
  const current = (status.llm && status.llm.current) || '—'
  const stateName = swap.state || 'idle'
  const lastResult = swap.last_result || null
  const primary = cfg.primary_model || slots.primary || ''
  return {
    status,
    swap,
    engines,
    models,
    activeEngine,
    current,
    stateName,
    primary,
    stateBusy: isBusy(stateName),
    secondary: slots.secondary || '',
    health: data.health || {},
    settings: data.settings || null,
    gpuModes: data.gpu_job_modes || {},
    gpuJob: status.gpu_job || null,
    // only engines SmartModelProvider manages can be switched from here
    managed: activeEngine.managed !== false,
    primaryMissing: !!primary && models.length > 0 && !models.some(m => m.name === primary),
    graceLeft: stateName === 'grace' && swap.grace_until ? Math.max(0, Math.ceil(swap.grace_until - Date.now() / 1000)) : null,
    lastError:
      stateName === 'failed'
        ? swap.stale
          ? t('runnerDied')
          : (lastResult && lastResult.detail && lastResult.detail.error) || t('lastSwapFailed')
        : null
  }
}

// Settings ▸ Plugins ▸ Smart-Model-Swap (▸ sub-page), the URL pluginSettingsHref builds.
const settingsHref = page => `/settings?tab=plugins&plugin=${ID}${page ? `&ppage=${page}` : ''}`
function go(path) {
  try {
    host.navigate(path)
  } catch (e) {
    /* host unavailable during hot reload */
  }
}

function LoadState({ error, onRetry }) {
  return jsx('div', {
    className: 'flex flex-col gap-2',
    children: error
      ? [
          jsx('div', { className: 'text-xs text-destructive', children: t('loadFailed', error) }, 'e'),
          jsx('div', { className: 'text-xs text-(--ui-text-tertiary)', children: t('loadFailedHint') }, 'h'),
          jsx('div', { children: jsx(Button, { variant: 'outline', size: 'sm', onClick: onRetry, children: t('retry') }) }, 'b')
        ]
      : jsxs(
          'div',
          { className: 'flex items-center gap-2 text-xs text-(--ui-text-tertiary)', children: [jsx(GlyphSpinner, {}, 's'), t('loadingState')] },
          'l'
        )
  })
}

// Loads /state for one surface and renders `body(d, act, data)` once it has an
// answer (the hooks always run, whatever the answer).
function WithState({ rest, body, gap }) {
  const { locale } = useI18n()
  LANG = langOf(locale || LANG)
  const query = useSmsState(rest)
  const act = useSmsActions(rest, query)
  if (!query.data) return jsx(LoadState, { error: query.isError ? errText(query.error) : null, onRetry: () => query.refetch() })
  return jsxs('div', {
    className: cn('flex min-w-0 flex-col', gap || 'gap-3'),
    children: [
      query.isError ? jsx('div', { className: 'text-xs text-destructive', children: t('staleData', errText(query.error)) }, 'stale') : null,
      ...[].concat(body(derive(query.data), act, query.data))
    ]
  })
}

// --------------------------------------------------------------------------- status + switch

function PrimaryMissing({ d, onPick }) {
  if (!d.primaryMissing) return null
  return jsxs('div', {
    role: 'alert',
    className: 'flex flex-wrap items-center gap-2 rounded-[6px] border border-(--ui-stroke-secondary) px-2.5 py-2 text-xs',
    children: [
      jsx('span', { style: WARN, className: 'flex shrink-0', children: jsx(Codicon, { name: 'warning', size: 14 }) }, 'i'),
      jsx('span', { className: 'min-w-0 flex-1', children: t('primaryMissing', d.primary) }, 't'),
      onPick ? jsx(Button, { variant: 'outline', size: 'sm', onClick: onPick, children: t('pickPrimary') }, 'b') : null
    ]
  })
}

function VramBars({ vram }) {
  if (!vram.length) return null
  return jsx('div', {
    className: 'flex flex-col gap-1',
    children: vram.map(g => {
      const pct = g.total_mib ? Math.round((g.used_mib / g.total_mib) * 100) : 0
      return jsxs(
        'div',
        {
          className: 'flex items-center gap-1.5 text-xs text-(--ui-text-tertiary)',
          title: g.name,
          children: [
            jsx('span', { className: 'shrink-0', style: { width: 44 }, children: `GPU ${g.gpu}` }, 'n'),
            jsx(
              'div',
              {
                role: 'meter',
                'aria-label': `GPU ${g.gpu} ${g.name || ''}`.trim(),
                'aria-valuemin': 0,
                'aria-valuemax': 100,
                'aria-valuenow': pct,
                className: 'h-1 min-w-0 flex-1 overflow-hidden rounded-full bg-(--ui-stroke-secondary)',
                children: jsx('div', { className: 'h-full rounded-full bg-(--ui-accent)', style: { width: `${pct}%` } })
              },
              'm'
            ),
            jsx('span', { className: 'shrink-0 tabular-nums', children: t('vramOf', (g.used_mib / 1024).toFixed(1), freeGb(g.total_mib)) }, 'v')
          ]
        },
        g.gpu
      )
    })
  })
}

// What is loaded right now, what the runner is doing and how the GPUs look.
function StatusBlock({ d }) {
  const { status, swap, current, stateName, stateBusy, gpuJob, activeEngine } = d
  const server = status.server || {}
  const comfy = status.comfyui || {}
  const comfyGpus = (comfy.vram || [])
    .filter(Boolean)
    .map(g => g.name || g.gpu || '')
    .filter(Boolean)
    .join(', ')
  return jsxs('div', {
    className: 'flex flex-col gap-1.5',
    children: [
      jsxs(
        'div',
        {
          className: 'flex items-center gap-2 text-sm font-medium',
          children: [
            jsx(StatusDot, { tone: stateTone(stateName) }, 'dot'),
            jsx('span', { className: 'min-w-0 flex-1 truncate', children: current === '—' && gpuJob ? t('gpuJobUnloaded') : current }, 'cur'),
            jsx('span', { className: 'shrink-0 text-xs font-normal text-(--ui-text-tertiary)', children: timeAgo(swap.updated_at) }, 'ago')
          ]
        },
        'hd'
      ),
      gpuJob
        ? jsx(
            'div',
            {
              style: WARN,
              className: 'text-xs',
              children: t(current === '—' ? 'gpuJobUnloadedNote' : 'gpuJobRunningNote', gpuJob.job, Math.floor((gpuJob.elapsed_s || 0) / 60))
            },
            'job'
          )
        : null,
      ...sysNotes(status, d.settings).map((n, i) => jsx('div', { className: 'text-xs text-(--ui-text-tertiary)', children: n }, 'sys' + i)),
      jsxs(
        'div',
        {
          className: 'flex flex-wrap items-center gap-x-3 gap-y-0.5 text-xs text-(--ui-text-tertiary)',
          children: [
            jsx(
              'span',
              {
                children:
                  d.graceLeft != null
                    ? t('graceCutover', d.graceLeft, swap.target || '…')
                    : stateBusy
                      ? `${stateName} → ${swap.target || '…'}`
                      : t('stateLabel', stateName)
              },
              's'
            ),
            jsx('span', { children: t('freeVram', status.total_free_gb != null ? freeGb(status.total_free_gb * 1024) : '?') }, 'v'),
            activeEngine.label ? jsx('span', { children: t('engineLabel', activeEngine.label) }, 'e') : null,
            server.summary ? jsx('span', { children: t('serverLabel', server.summary) }, 'sv') : null,
            comfy.up ? jsx('span', { children: t('comfyOnGpu', comfyGpus ? ` (${comfyGpus})` : '') }, 'c') : null
          ]
        },
        'meta'
      ),
      jsx(VramBars, { vram: Array.isArray(status.vram) ? status.vram : [] }, 'vram'),
      d.lastError ? jsx('div', { role: 'alert', className: 'text-xs text-destructive', children: d.lastError }, 'err') : null
    ]
  })
}

function pickSlotFor(act) {
  return (slot, name) =>
    act.call('/slots', { slot, model: name }).then(r => {
      if (r && r.ok) act.flash('ok', r.exchanged ? t('slotsExchanged') : `${slot === 'primary' ? t('primary') : t('secondary')}: ${name}`)
    })
}

// Primary ⇄ secondary: a model picker on each side of one switch.
function SwitchBlock({ d, act }) {
  const { current, primary, secondary, stateBusy, swap, models, managed } = d
  const { busy, call, flash } = act
  const onSecondary = stateBusy ? swap.action === 'swap' : current !== '—' && current !== primary
  const switchDisabled = stateBusy || !managed || !!busy || (!onSecondary && current !== '—' && (!secondary || secondary === primary))
  const options = models.map(m => ({ value: m.name, label: m.name }))
  const pickSlot = pickSlotFor(act)

  function toggle() {
    if (onSecondary || current === '—')
      call('/restore', {}, 'restore').then(r => r && r.ok && flash('ok', t('switchingToPrimary', primary)))
    else call('/swap', { model: secondary }, 'swap').then(r => r && r.ok && flash('ok', t('switchingToSecondary', secondary)))
  }
  function dryRun() {
    call('/swap', { model: secondary, dry_run: true }, 'dry', true).then(r => {
      if (!r) return
      const pf = r.preflight || {}
      const bad = (pf.checks || []).find(c => !c.ok)
      if (r.ok) flash('ok', t('dryRunOk', secondary, pf.available_gb))
      else flash('bad', t('dryRunFailed', bad ? `${bad.check} — ${bad.detail}` : r.error || (r.busy ? t('swapInProgress') : t('failed'))))
    })
  }
  const cap = on => cn('text-xs font-medium uppercase tracking-wide', on ? 'text-(--ui-accent)' : 'text-(--ui-text-tertiary)')
  const side = (slot, value, on, alignEnd) =>
    jsxs(
      'div',
      {
        className: cn('flex min-w-0 flex-1 flex-col gap-1', alignEnd && 'items-end'),
        children: [
          jsx('span', { className: cap(on), children: slot === 'primary' ? t('primary') : t('secondary') }, 'l'),
          jsx(
            Pick,
            {
              label: slot === 'primary' ? t('primary') : t('secondary'),
              value,
              disabled: stateBusy || !!busy,
              onChange: v => pickSlot(slot, v),
              options,
              className: 'w-full'
            },
            'p'
          )
        ]
      },
      slot
    )

  return jsxs('div', {
    className: 'flex flex-col gap-2',
    children: [
      jsxs(
        'div',
        {
          className: 'flex items-end gap-2',
          children: [
            side('primary', primary, !stateBusy && current === primary, false),
            jsx(
              'button',
              {
                type: 'button',
                role: 'switch',
                'aria-checked': onSecondary ? 'true' : 'false',
                'aria-label': t('switchAria'),
                title: onSecondary ? t('backToPrimary') : t('switchToSecondary'),
                disabled: switchDisabled,
                onClick: toggle,
                className: cn(
                  'relative mb-1 h-6 shrink-0 rounded-full border border-(--ui-stroke-secondary) transition-colors',
                  switchDisabled ? 'cursor-not-allowed opacity-50' : 'cursor-pointer hover:bg-(--chrome-action-hover)'
                ),
                style: { width: 44 },
                children: jsx('span', {
                  className: 'absolute size-4 rounded-full bg-(--ui-accent) transition-transform',
                  style: { left: 3, top: 3, transform: onSecondary ? 'translateX(20px)' : 'none' }
                })
              },
              'sw'
            ),
            side('secondary', secondary, !stateBusy && onSecondary, true)
          ]
        },
        'row'
      ),
      jsxs(
        'div',
        {
          className: 'flex items-center gap-2',
          children: [
            jsx(
              Button,
              { variant: 'outline', size: 'sm', loading: busy === 'dry', disabled: stateBusy || !secondary || !managed, onClick: dryRun, children: t('testSwap') },
              'dry'
            ),
            busy === 'swap' || busy === 'restore' ? jsx(GlyphSpinner, { className: 'text-xs' }, 'sp') : null
          ]
        },
        'act'
      ),
      !managed ? jsx('div', { className: 'text-xs text-(--ui-text-tertiary)', children: t('activeEngineWip') }, 'wip') : null
    ]
  })
}

// --------------------------------------------------------------------------- Settings ▸ Plugins ▸ Smart-Model-Swap

// A settings page body: the host draws the title and breadcrumb; this keeps
// the rows to a readable width (inline: the precompiled CSS has no max-w-[…]).
function SettingsBody({ rest, body }) {
  return jsx('div', {
    className: 'w-full pb-6 text-sm',
    style: { maxWidth: 960 },
    children: jsx(WithState, { rest, body, gap: 'gap-4' })
  })
}

function Section({ title, children, aside }) {
  return jsxs('section', {
    className: 'flex flex-col',
    children: [
      jsxs(
        'div',
        {
          className: 'mb-1 flex items-center gap-2 pt-2 text-[length:var(--conversation-text-font-size)] font-medium',
          children: [jsx('h3', { children: title }, 't'), aside ? jsx('div', { className: 'ml-auto flex items-center gap-2', children: aside }, 'a') : null]
        },
        'hd'
      ),
      ...[].concat(children)
    ]
  })
}

function IdleRow({ s, disabled, onSave }) {
  const [idle, setIdle] = useState(null) // text being edited; null = show the saved value
  const idleText = idle == null ? String(s.idle_restore_min ?? '') : idle
  const idleNum = /^\d+$/.test(idleText.trim()) ? parseInt(idleText, 10) : NaN
  const idleBad = idle != null && !(idleNum >= 0 && idleNum <= 720)
  function commit() {
    if (idle == null || idleBad) return
    if (idleNum === s.idle_restore_min) return setIdle(null)
    Promise.resolve(onSave('idle_restore_min', idleNum)).then(() => setIdle(null))
  }
  return jsx(ListRow, {
    title: t('setIdle'),
    description: idleBad ? jsx('span', { className: 'text-destructive', children: t('setIdleBad') }) : t('setIdleHint'),
    action: jsxs('div', {
      className: 'flex items-center gap-2',
      children: [
        jsx(
          Input,
          {
            size: 'sm',
            inputMode: 'numeric',
            'aria-label': t('setIdle'),
            'aria-invalid': idleBad ? 'true' : 'false',
            value: idleText,
            disabled,
            onChange: e => setIdle(e.target.value),
            onBlur: commit,
            onKeyDown: e => (e.key === 'Enter' ? commit() : e.key === 'Escape' ? setIdle(null) : null),
            className: 'text-right tabular-nums',
            style: { width: 72 }
          },
          'in'
        ),
        jsx('span', { className: 'text-xs text-(--ui-text-tertiary)', children: t('setIdleUnit') }, 'u')
      ]
    })
  })
}

const saveSettingFor = act => (key, value) =>
  act.call('/settings', { key, value }, 'setting').then(r => {
    if (r && r.ok) act.flash('ok', t('setSaved'))
    return r
  })

const PICK_W = { width: 240 }

// Landing page: which models, which engine, and the automation switches.
function GeneralSettings({ rest }) {
  return jsx(SettingsBody, {
    rest,
    body: (d, act) => {
      const s = d.settings || {}
      const disabled = !!act.busy
      const save = saveSettingFor(act)
      const pickSlot = pickSlotFor(act)
      const options = d.models.map(m => ({ value: m.name, label: m.name }))
      const slotPick = (slot, value) =>
        jsx(Pick, {
          label: slot === 'primary' ? t('primary') : t('secondary'),
          value,
          options,
          disabled: disabled || d.stateBusy,
          onChange: v => pickSlot(slot, v),
          style: PICK_W
        })
      const engineOptions = d.engines.map(e => ({
        value: e.id,
        disabled: e.status === 'wip',
        label: e.label + (e.status === 'wip' ? ` · ${t('underConstruction')}` : '')
      }))
      return [
        jsx(PrimaryMissing, { d }, 'miss'),
        jsx(
          Section,
          {
            title: t('slotsTitle'),
            children: [
              jsx(ListRow, { title: t('primary'), description: t('primaryHint'), action: slotPick('primary', d.primary) }, 'p'),
              jsx(ListRow, { title: t('secondary'), description: t('secondaryHint'), action: slotPick('secondary', d.secondary) }, 's'),
              jsx(
                ListRow,
                {
                  title: t('activeEngineRow'),
                  description: t('activeEngineHint'),
                  action: jsx(Pick, {
                    label: t('activeEngineRow'),
                    value: d.activeEngine.id || '',
                    options: engineOptions,
                    disabled,
                    style: PICK_W,
                    onChange: id =>
                      act.call('/engines/select', { engine: id }).then(r => {
                        const e = d.engines.find(x => x.id === id)
                        if (r && r.ok) act.flash('ok', t('activeEngineFlash', (e && e.label) || id))
                      })
                  })
                },
                'e'
              )
            ]
          },
          'slots'
        ),
        d.settings
          ? jsx(
              Section,
              {
                title: t('automationTitle'),
                children: [
                  jsx(
                    ToggleRow,
                    { label: t('setAutostart'), description: t('setAutostartHint'), checked: !!s.autostart_primary, disabled, onChange: v => save('autostart_primary', v) },
                    'a'
                  ),
                  jsx(
                    ToggleRow,
                    { label: t('setRecover'), description: t('setRecoverHint'), checked: !!s.auto_recover, disabled, onChange: v => save('auto_recover', v) },
                    'r'
                  ),
                  jsx(IdleRow, { s, disabled, onSave: save }, 'i'),
                  jsx(
                    ToggleRow,
                    {
                      label: t('setComfyFree'),
                      description: t('setComfyFreeHint'),
                      checked: s.comfy_free_on_idle !== false,
                      disabled,
                      onChange: v => save('comfy_free_on_idle', v)
                    },
                    'c'
                  )
                ]
              },
              'auto'
            )
          : null,
        jsx(Notice, { msg: act.msg }, 'msg')
      ]
    }
  })
}

// What gpu_job.sh does with the LLM during a VRAM-heavy job, and what answers after it.
function GpuSettings({ rest }) {
  return jsx(SettingsBody, {
    rest,
    body: (d, act) => {
      const gm = d.gpuModes
      const list = gm.modes || []
      const on = list.find(m => m.id === gm.mode) || null
      const degraded = !!(gm.layout && gm.layout.degraded)
      const s = d.settings || {}
      const disabled = !!act.busy
      return [
        list.length
          ? jsx(
              ListRow,
              {
                title: t('gpuModeTitle'),
                description: t('gpuModeRowHint'),
                action: jsx(Pick, {
                  label: t('gpuModeTitle'),
                  value: gm.mode || '',
                  disabled,
                  style: { width: 280 },
                  options: list.map(m => ({ value: m.id, label: m.label })),
                  onChange: id => {
                    const m = list.find(x => x.id === id) || { id, label: id }
                    act.call('/gpu_job/mode', { mode: id }, 'gpumode').then(r => r && r.ok && act.flash('ok', t('gpuModeSaved', m.label)))
                  }
                }),
                below: on
                  ? jsxs('div', {
                      className: 'mt-2 flex flex-col gap-1 rounded-[6px] border border-(--ui-stroke-secondary) px-2.5 py-2 text-xs',
                      children: [
                        jsx('span', { className: 'text-(--ui-text-secondary)', children: on.description }, 'd'),
                        gm.summary
                          ? jsx(
                              'span',
                              { className: degraded ? '' : 'text-foreground', style: degraded ? WARN : undefined, children: `${t('gpuModeNow')} ${gm.summary}` },
                              'n'
                            )
                          : null
                      ]
                    })
                  : null
              },
              'mode'
            )
          : null,
        d.settings
          ? jsx(
              ListRow,
              {
                title: t('setAfterJob'),
                description: t('setAfterJobHint'),
                action: jsx(SegmentedControl, {
                  value: s.after_gpu_job,
                  disabled,
                  sizing: 'auto',
                  options: [
                    { id: 'small', label: t('setAfterSmall') },
                    { id: 'primary', label: t('setAfterPrimary') }
                  ],
                  onChange: v => (v === s.after_gpu_job ? null : saveSettingFor(act)('after_gpu_job', v))
                })
              },
              'after'
            )
          : null,
        jsx(Notice, { msg: act.msg }, 'msg')
      ]
    }
  })
}

const AUTO_GRID = { gridTemplateColumns: 'repeat(auto-fit, minmax(320px, 1fr))' }

function EngineSettings({ rest }) {
  return jsx(SettingsBody, {
    rest,
    body: (d, act) => [
      jsx(
        'div',
        {
          className: 'grid items-start gap-3',
          style: AUTO_GRID,
          children: d.engines.map(e => jsx(EngineRow, { e, health: d.health[e.id], onCall: act.call, flash: act.flash }, e.id))
        },
        'list'
      ),
      jsx('div', { className: 'text-xs text-(--ui-text-tertiary)', children: t('smpStartsEngine') }, 'hint'),
      jsx(Notice, { msg: act.msg }, 'msg')
    ]
  })
}

function ModelsSettings({ rest }) {
  const [editor, setEditor] = useState(null) // {name}: model open in the editor (null name = new)
  return jsx(SettingsBody, {
    rest,
    body: (d, act) => [
      jsx(PrimaryMissing, { d, onPick: () => go(settingsHref()) }, 'miss'),
      jsx(
        Section,
        {
          title: t('modelsHeader', d.models.length),
          aside: editor
            ? null
            : jsx(Button, {
                variant: 'outline',
                size: 'sm',
                onClick: () => setEditor({ name: null }),
                children: [jsx(Codicon, { name: 'add', size: 12 }, 'i'), ' ' + t('addModel')]
              }),
          children: d.models.map(m =>
            jsx(
              ModelRow,
              {
                m,
                isPrimary: m.name === d.primary,
                isSecondary: m.name === d.secondary,
                editing: !!editor && editor.name === m.name,
                onEdit: n => setEditor({ name: n })
              },
              m.name
            )
          )
        },
        'list'
      ),
      editor
        ? jsx(
            ModelEditor,
            {
              name: editor.name,
              engines: d.engines,
              primary: d.primary,
              models: d.models,
              rest,
              onCall: act.call,
              flash: act.flash,
              onSelect: n => setEditor({ name: n }),
              onClose: () => setEditor(null)
            },
            'ed:' + (editor.name || '__new__')
          )
        : null,
      jsx(Notice, { msg: act.msg }, 'msg')
    ]
  })
}

function ParamsSettings({ rest }) {
  return jsx(SettingsBody, {
    rest,
    body: (d, act, data) => [
      jsx(
        ParamsEditor,
        { models: d.models, specs: data.param_specs || [], current: d.current, primary: d.primary, onCall: act.call, alwaysOpen: true },
        'p'
      )
    ]
  })
}

function ProviderSettings({ rest }) {
  return jsx(SettingsBody, { rest, body: (d, act, data) => [jsx(ProviderCard, { provider: data.provider, onCall: act.call }, 'p')] })
}

// --------------------------------------------------------------------------- Model Swap page (/smart-model-swap)

const SUBPAGES = [
  ['', 'settingsGeneral', 'settings-gear'],
  ['gpu', 'settingsGpu', 'circuit-board'],
  ['engines', 'settingsEngines', 'server-process'],
  ['models', 'settingsModels', 'symbol-class'],
  ['params', 'settingsParams', 'settings'],
  ['provider', 'settingsProvider', 'plug']
]

function LogCard({ lines, live }) {
  const [open, setOpen] = useState(false)
  return jsx(Card, {
    title: t('runnerLog'),
    action: jsx(Button, {
      variant: 'ghost',
      size: 'sm',
      'aria-expanded': open ? 'true' : 'false',
      'aria-label': t('runnerLog'),
      onClick: () => setOpen(o => !o),
      children: jsx(Codicon, { name: open ? 'chevron-down' : 'chevron-right', size: 12 })
    }),
    children: open
      ? jsxs('pre', {
          className: 'max-h-72 overflow-y-auto font-mono text-[11px] leading-relaxed whitespace-pre-wrap break-all text-(--ui-text-tertiary)',
          children: [(lines || []).join('\n') || t('noLogsYet'), live ? jsx(GlyphSpinner, { className: 'mt-1 inline-block text-xs' }, 's') : null]
        })
      : null
  })
}

const iconLabel = (icon, text) => [jsx(Codicon, { name: icon, size: 12 }, 'i'), ' ' + text]

function SwapPage({ rest }) {
  return jsx('div', {
    className: 'h-full w-full overflow-y-auto',
    children: jsx('div', {
      className: 'mx-auto w-full px-6 py-5 text-sm',
      style: { maxWidth: 960 },
      children: jsx(WithState, {
        rest,
        gap: 'gap-4',
        body: (d, act, data) => [
          jsxs(
            'div',
            {
              className: 'flex items-center gap-2',
              children: [
                jsx(Codicon, { name: 'arrow-swap', size: 16 }, 'i'),
                jsx('h1', { className: 'text-base font-semibold', children: 'Model Swap' }, 't'),
                jsx(
                  'div',
                  {
                    className: 'ml-auto',
                    children: jsx(Button, { variant: 'ghost', size: 'sm', onClick: () => go(settingsHref()), children: iconLabel('settings-gear', t('configTitle')) })
                  },
                  'cfg'
                )
              ]
            },
            'hd'
          ),
          jsx(PrimaryMissing, { d, onPick: () => go(settingsHref()) }, 'miss'),
          jsxs(
            'div',
            {
              className: 'grid items-start gap-4',
              style: { gridTemplateColumns: 'repeat(auto-fit, minmax(340px, 1fr))' },
              children: [
                jsx(Card, { title: t('statusTitle'), children: jsx(StatusBlock, { d }, 'b') }, 'st'),
                jsx(Card, { title: t('switchTitle'), children: [jsx(SwitchBlock, { d, act }, 'sw'), jsx(Notice, { msg: act.msg }, 'n')] }, 'sw')
              ]
            },
            'grid'
          ),
          jsx(
            Card,
            {
              title: t('configTitle'),
              children: [
                jsx('div', { className: 'text-xs text-(--ui-text-tertiary)', children: t('configHint') }, 'h'),
                jsxs(
                  'div',
                  {
                    className: 'flex flex-wrap gap-1.5',
                    children: [
                      ...SUBPAGES.map(([id, key, icon]) =>
                        jsx(Button, { variant: 'outline', size: 'sm', onClick: () => go(settingsHref(id)), children: iconLabel(icon, t(key)) }, id || 'general')
                      ),
                      jsx(
                        Button,
                        { variant: 'ghost', size: 'sm', onClick: () => go(`/settings?tab=plugins&agent=${ID}`), children: iconLabel('symbol-property', t('agentSettings')) },
                        'agent'
                      )
                    ]
                  },
                  'links'
                )
              ]
            },
            'cfg'
          ),
          jsx(LogCard, { lines: data.log_tail, live: d.stateBusy }, 'log')
        ]
      })
    })
  })
}

// --------------------------------------------------------------------------- side pane (compact)

// Operational only: status, VRAM and the switch. Everything else is in Settings.
function SwapPane({ rest }) {
  return jsx('div', {
    className: 'h-full overflow-y-auto p-3 text-sm',
    children: jsx(WithState, {
      rest,
      body: (d, act) => [
        jsx(PrimaryMissing, { d, onPick: () => go(settingsHref()) }, 'miss'),
        jsx(StatusBlock, { d }, 'st'),
        jsx(SwitchBlock, { d, act }, 'sw'),
        jsx(Notice, { msg: act.msg }, 'n'),
        jsx('div', { children: jsx(Button, { variant: 'outline', size: 'sm', onClick: openPage, children: iconLabel('link-external', t('openModelSwap')) }) }, 'open')
      ]
    })
  })
}

// --------------------------------------------------------------------------- statusbar chip

function SwapChip({ rest }) {
  const { locale } = useI18n()
  LANG = langOf(locale || LANG)
  const query = useSmsState(rest)
  const data = query.data
  const status = (data && data.status) || {}
  const swap = status.swap || {}
  const stateName = swap.state || 'idle'
  const current = (status.llm && status.llm.current) || ''
  const label = isBusy(stateName)
    ? `${stateName} → ${swap.target || '…'}`
    : stateName === 'failed'
      ? t('swapFailed')
      : current || (status.gpu_job ? t('gpuJobShort') : 'idle')
  return jsx(Tip, {
    label: `Smart-Model-Swap — ${label} · ${t('openTip')}`,
    children: jsxs('button', {
      type: 'button',
      'aria-label': `Smart-Model-Swap — ${label}`,
      onClick: () => {
        haptic('selection')
        openPage()
      },
      className: cn(
        'inline-flex h-full items-center gap-1.5 px-1.5 text-[0.6875rem] transition-colors',
        'text-(--ui-text-tertiary) hover:bg-(--chrome-action-hover) hover:text-foreground'
      ),
      children: [
        jsx(StatusDot, { tone: stateTone(stateName), className: 'size-2' }, 'd'),
        jsx('span', { className: 'truncate', style: { maxWidth: 112 }, children: label }, 'l')
      ]
    })
  })
}

// --------------------------------------------------------------------------- registration

export default {
  id: ID,
  name: 'Smart-Model-Swap',
  register(ctx) {
    const rest = ctx.rest || (() => Promise.reject(new Error(t('restUnavailable'))))
    // ctx.rest is already scoped to /api/plugins/<id>; add the UI language.
    const boundRest = (path, opts) => (opts ? rest(withLang(path), { method: 'POST', body: opts.body }) : rest(withLang(path)))

    // The app's language (not the browser's): a one-key bundle tells which
    // one the host resolves; older SDKs fall back to navigator.language.
    const i18n = ctx.i18n || null
    if (i18n && typeof i18n.register === 'function') i18n.register({ es: { smsLang: 'es' }, en: { smsLang: 'en' } })
    const appLang = () => {
      try {
        const v = i18n && i18n.t('smsLang')
        if (v === 'es' || v === 'en') return v
      } catch (e) {
        /* older SDK */
      }
      return langOf(typeof navigator !== 'undefined' ? navigator.language : 'es')
    }
    LANG = appLang()

    // Area ids are written as strings (ROUTES_AREA = 'routes', SIDEBAR_NAV_AREA =
    // 'sidebar.nav', PALETTE_AREA = 'palette') so the file still loads on an SDK
    // that does not export one of the constants.
    ctx.registerMany([
      // Full page: the Webapp / Desktop counterpart of the old dashboard tab.
      { id: 'page', area: 'routes', data: { path: PAGE_PATH }, render: () => jsx(SwapPage, { rest: boundRest }) },
      { id: 'pane', area: 'panes', title: 'Model Swap', data: { placement: 'right', width: '312px' }, render: () => jsx(SwapPane, { rest: boundRest }) },
      { id: 'chip', area: 'statusBar.right', order: 120, render: () => jsx(SwapChip, { rest: boundRest }) }
    ])

    // Labels in these are read once: register them again when the host
    // language changes (the components re-read it on every render).
    const registerLabels = () =>
      ctx.registerMany([
        { id: 'nav', area: 'sidebar.nav', order: 60, data: { codicon: 'arrow-swap', label: t('navLabel'), path: PAGE_PATH } },
        {
          id: 'open',
          area: 'palette',
          data: {
            id: 'smart-model-swap.open',
            label: t('openPage'),
            keywords: ['model', 'swap', 'modelo', 'llama', 'vram', 'gpu', 'smart-model-swap'],
            run: openPage
          }
        }
      ])
    const settingsPage = () => ({
      id: 'settings',
      title: 'Smart-Model-Swap',
      icon: 'arrow-swap',
      render: () => jsx(GeneralSettings, { rest: boundRest }),
      children: [
        { id: 'gpu', title: t('settingsGpu'), render: () => jsx(GpuSettings, { rest: boundRest }) },
        { id: 'engines', title: t('settingsEngines'), render: () => jsx(EngineSettings, { rest: boundRest }) },
        { id: 'models', title: t('settingsModels'), render: () => jsx(ModelsSettings, { rest: boundRest }) },
        { id: 'params', title: t('settingsParams'), render: () => jsx(ParamsSettings, { rest: boundRest }) },
        { id: 'provider', title: t('settingsProvider'), render: () => jsx(ProviderSettings, { rest: boundRest }) }
      ]
    })
    // Settings ▸ Plugins: the plugin's own pages; the host adds the generic
    // config_schema form as the "Agent settings" sub-page. Optional on older SDKs.
    const canSettings = typeof ctx.registerSettingsPage === 'function'
    const registerSettings = () => (canSettings ? ctx.registerSettingsPage(settingsPage()) : null)

    let disposeLabels = registerLabels()
    let disposeSettings = registerSettings()
    if (i18n && typeof i18n.onLocaleChange === 'function') {
      i18n.onLocaleChange(() => {
        LANG = appLang()
        if (typeof disposeLabels === 'function') disposeLabels()
        disposeLabels = registerLabels()
        if (typeof disposeSettings === 'function') disposeSettings()
        disposeSettings = registerSettings()
      })
    }
  }
}
