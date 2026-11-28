import Configs from './Configs'

const diagnostics = {
    'Projection': { 'Maximum intensity': 0 },
    'Ray': {
        'Discarded': 101, 'Direction': 102, 'Direction signs': 103, 'Step distance': 104,
        'Entry distance': 105, 'Exit distance': 106, 'Span': 107, 'Entry position': 108,
        'Exit position': 109, 'Dominant axis': 110, 'Quadrant': 111, 'Group': 112,
        'Reversed': 113, 'Phase': 114,
    },
    'Block': {
        'Step radius': 401, 'Empty': 402, 'Terminated': 403, 'Coordinates': 404,
        'Entry step': 405, 'Exit step': 406, 'Entry distance': 407, 'Exit distance': 408, 'Span': 409,
    },
    'Cell': {
        'Terminated': 202, 'Coordinates': 204, 'Exit step': 205, 'Entry distance': 206,
        'Exit distance': 207, 'Span': 208, 'Far distances': 209,
    },
    'Trace': {
        'Terminated': 302, 'Distance': 303, 'Position': 304, 'Value': 305,
    },
    'Winning sample': {
        'Terminated': 451, 'Update': 452, 'MIP depth': 453, 'Position': 454, 'Intensity': 455,
        'Normal': 456, 'Gradient': 457, 'Steepness': 458, 'Curvatures': 459,
    },
    'Cubic': { 'Maximize': 801, 'Coefficients': 802, 'Bernstein coefficients': 803, 'Argmax': 804, 'Maximum value': 805 },
    'Counters': {
        'Cells': 901, 'Traces': 902, 'MIP updates': 903, 'Maxima': 904,
        'Blocks': 905, 'Texture fetches': 907, 'Volume fetches': 908, 'Distance fetches': 909,
    },
}

const fields = ['projection', 'display', 'debug']
const dimensions = vector => vector.toArray().join(' × ')

export default class GUI
{
    constructor(viewer)
    {
        this.viewer = viewer
        const nodes = [...document.querySelectorAll('[id]')]
        this.elements = Object.fromEntries(nodes.map(node => [node.id, node]))
        this.fields = fields.map(name => this.elements[`${name}-fields`])
        this.scanFields = this.elements['scan-fields']
        this.viewButtons = [...document.querySelectorAll('[data-view]')]
        this.attachTabs()
        this.attachSettings()
        this.attachDiagnostics()
        this.attachScanActions()
        this.scanFields.disabled = false
        this.elements['open-scan'].disabled = false
    }

    attachTabs()
    {
        const tablist = document.querySelector('[role="tablist"]')
        const tabs = [...tablist.querySelectorAll('[role="tab"]')]
        const activate = tab => {
            for (const item of tabs)
            {
                const active = item === tab
                item.tabIndex = active ? 0 : -1
                item.setAttribute('aria-selected', active)
                this.elements[item.getAttribute('aria-controls')].hidden = !active
            }
        }

        for (const tab of tabs) tab.addEventListener('click', () => activate(tab))
        tablist.addEventListener('keydown', event => {
            const index = tabs.indexOf(event.target)
            if (index < 0) return
            const next = {
                ArrowLeft: (index + tabs.length - 1) % tabs.length,
                ArrowRight: (index + 1) % tabs.length,
                Home: 0,
                End: tabs.length - 1,
            }[event.key]
            if (next === undefined) return
            event.preventDefault()
            activate(tabs[next])
            tabs[next].focus()
        })
    }

    attachSettings()
    {
        const viewer = this.viewer
        const configs = viewer.configs
        const material = viewer.world.viewer.material
        const elements = this.elements
        const palette = elements.palette
        for (const name of Configs.Colormaps) palette.add(new Option(name[0].toUpperCase() + name.slice(1), name))
        palette.value = configs.colormap
        palette.addEventListener('change', () => configs.set('colormap', palette.value))
        elements.traversal.value = configs.marchingMethod
        elements.traversal.addEventListener('change', () => configs.set('marchingMethod', elements.traversal.value))
        elements.skipping.value = configs.skippingMethod
        elements.skipping.addEventListener('change', () => configs.set('skippingMethod', elements.skipping.value))
        const skippingEnabled = elements['skipping-enabled']
        skippingEnabled.addEventListener('change', () => viewer.setSkipping(skippingEnabled.checked))

        const blockSize = elements['block-size']
        const shadowMapMethod = elements['shadow-map-method']
        for (const size of Configs.BlockSizes) blockSize.add(new Option(String(size), size))
        blockSize.addEventListener('change', () => this.syncAcceleration())
        shadowMapMethod.addEventListener('change', () => this.syncAcceleration())
        elements['apply-map'].addEventListener('click', () => {
            viewer.applyAccelerationSettings(Number(blockSize.value), shadowMapMethod.value)
        })
        this.syncAcceleration(true)

        const low = elements['window-low']
        const high = elements['window-high']
        const updateWindow = () => {
            // Keep the range inputs one step apart so the shader always has a positive interval.
            low.max = (Number(high.value) - 0.005).toFixed(3)
            high.min = (Number(low.value) + 0.005).toFixed(3)
            const shading = material.uniforms.u_shading.value
            shading.window_low = Number(low.value)
            shading.window_high = Number(high.value)
            elements['window-low-value'].value = shading.window_low.toFixed(3)
            elements['window-high-value'].value = shading.window_high.toFixed(3)
            viewer.invalidate()
        }
        low.addEventListener('input', updateWindow)
        high.addEventListener('input', updateWindow)
        elements['reset-window'].addEventListener('click', () => {
            low.value = '0'
            high.value = '1'
            updateWindow()
        })

        elements['motion-quality'].addEventListener('change', event => {
            viewer.motionQuality = event.target.checked
            viewer.invalidate()
        })
        elements['reset-view'].addEventListener('click', () => viewer.world.startCameraFromViewer())
        elements['fps-toggle'].addEventListener('click', () => {
            viewer.measureFPS = !viewer.measureFPS
            elements['fps-toggle'].setAttribute('aria-pressed', viewer.measureFPS)
            viewer.resetFPS()
            viewer.invalidate()
        })

    }

    attachDiagnostics()
    {
        const viewer = this.viewer
        const configs = viewer.configs
        const material = viewer.world.viewer.material
        const elements = this.elements
        const debug = material.uniforms.u_debug.value
        const debugSelect = elements['debug-view']
        const enabled = elements['diagnostics-enabled']
        const controls = elements['diagnostic-controls']
        const advanced = elements['advanced-diagnostics']
        for (const [label, options] of Object.entries(diagnostics))
        {
            const group = document.createElement('optgroup')
            group.label = label
            for (const [name, value] of Object.entries(options)) group.append(new Option(name, value))
            debugSelect.append(group)
        }
        const setView = value => {
            debugSelect.value = value
            debug.option = value
            for (const button of this.viewButtons)
                button.setAttribute('aria-pressed', Number(button.dataset.view) === value)
            viewer.invalidate()
        }
        debugSelect.addEventListener('change', () => setView(Number(debugSelect.value)))
        for (const button of this.viewButtons)
            button.addEventListener('click', () => setView(Number(button.dataset.view)))

        const options = elements['debug-options']
        const toggles = Object.entries({
            BERNSTEIN_ENABLED: 'Bernstein bounds',
            VARIATION_ENABLED: 'Distance variation',
        }).map(([define, name]) => {
            const input = document.createElement('input')
            input.type = 'checkbox'
            input.checked = Boolean(material.defines[define])
            input.addEventListener('change', updateAdvanced)
            const label = document.createElement('label')
            label.className = 'check-row'
            label.append(input, name)
            options.append(label)
            return { define, input }
        })

        function updateAdvanced()
        {
            for (const { define, input } of toggles)
                material.defines[define] = Number(enabled.checked && input.checked)
            material.needsUpdate = true
            viewer.invalidate()
        }

        enabled.checked = configs.debugEnabled
        enabled.addEventListener('change', () => {
            const active = enabled.checked
            controls.hidden = controls.disabled = !active
            elements['debug-shortcuts'].hidden = !active
            if (!active)
            {
                advanced.open = false
                setView(0)
            }
            configs.set('debugEnabled', active)
            updateAdvanced()
        })
    }

    attachScanActions()
    {
        const elements = this.elements
        const file = elements['scan-file']
        for (const id of ['open-scan', 'open-local-scan'])
            elements[id].addEventListener('click', () => file.click())
        file.addEventListener('change', () => {
            if (file.files[0]) this.viewer.loadLocal(file.files[0])
            file.value = ''
        })
        const detail = elements['scan-detail']
        detail.addEventListener('change', () => this.viewer.loadDemo(detail.value))
        elements['load-demo'].addEventListener('click', () => this.viewer.loadDemo(detail.value))
        elements['retry-load'].addEventListener('click', () => this.viewer.loadDemo(detail.value))
        elements['dismiss-load'].addEventListener('click', () => {
            elements['load-status'].hidden = true
            this.setState('Scan ready', 'ready')
        })
    }

    syncAcceleration(resetDraft = false)
    {
        const { configs, loading } = this.viewer
        const elements = this.elements
        const size = elements['block-size']
        const method = elements['shadow-map-method']
        if (resetDraft)
        {
            size.value = configs.blockSize
            method.value = configs.shadowMapMethod
        }
        elements['acceleration-fields'].disabled = Boolean(loading)
        elements['skipping-enabled'].checked = configs.skippingEnabled
        elements.skipping.disabled = Boolean(loading) || !configs.skippingEnabled
        elements['apply-map'].disabled = Number(size.value) === configs.blockSize && method.value === configs.shadowMapMethod
    }

    setState(message, state)
    {
        this.elements['viewer-state'].textContent = message
        this.elements['status-dot'].dataset.state = state
    }

    showLoading(title, message, acceleration = false)
    {
        const elements = this.elements
        this.syncAcceleration()
        elements['open-scan'].disabled = true
        this.scanFields.disabled = true
        elements['load-status'].hidden = false
        elements['load-status'].classList.toggle('replacement', Boolean(this.viewer.scan))
        elements['load-title'].textContent = title
        elements['load-message'].textContent = message
        elements['retry-load'].hidden = true
        elements['dismiss-load'].hidden = true
        const bar = elements['load-progress']
        bar.hidden = false
        bar.removeAttribute('value')
        this.setState(acceleration ? 'Rebuilding acceleration map' : 'Loading scan', 'loading')
    }

    updateLoadProgress(progress)
    {
        this.elements['load-progress'].value = progress
    }

    finishLoading(error, acceleration = false)
    {
        const elements = this.elements
        const hasScan = Boolean(this.viewer.scan)
        this.scanFields.disabled = false
        elements['open-scan'].disabled = false
        elements['load-progress'].hidden = true
        if (error)
        {
            elements['load-title'].textContent = acceleration ? 'Could not rebuild acceleration map' : 'Could not open scan'
            elements['load-message'].textContent = error.message
            elements['retry-load'].hidden = hasScan
            elements['dismiss-load'].hidden = !hasScan
            const state = acceleration ? 'Map rebuild failed' : hasScan ? 'Replacement failed' : 'Scan unavailable'
            this.setState(state, 'error')
        }
        else
        {
            elements['load-status'].hidden = true
            this.setState('Scan ready', 'ready')
        }
    }

    showScan(scan, map)
    {
        const elements = this.elements
        elements['scan-type'].textContent = scan.local ? 'Local volume' : 'CT angiography'
        elements['scan-title'].textContent = scan.title
        elements['scan-description'].textContent = scan.local ? 'Single-volume NIfTI' : `Bundled CTA · ${scan.label}`
        if (scan.id) elements['scan-detail'].value = scan.id

        elements['source-grid'].textContent = map.sourceDimensions.join(' × ')
        elements['render-grid'].textContent = dimensions(map.dimensions)
        elements['voxel-spacing'].textContent = map.spacing.toArray().map(value => (1000 * value).toPrecision(3)).join(' × ') + ' mm'
        for (const field of this.fields) field.disabled = false
        elements['viewport-tools'].hidden = false
        elements['fps-toggle'].disabled = false
    }

    updateBuffer(context, reduced)
    {
        this.elements['draw-buffer'].textContent = `${context.drawingBufferWidth} × ${context.drawingBufferHeight}${reduced ? ' · Motion' : ''}`
    }

    updateFPS(text)
    {
        this.elements['fps-value'].textContent = text
    }
}
