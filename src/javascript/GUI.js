import Configs from './Configs'
import { MAX_ENCODABLE_DISTANCES } from './Computes/Programs/ComputePackedDistanceTexture'
import OrientationCube from './Utils/OrientationCube'
import RayGroupCube from './Utils/RayGroupCube'
import TraversalLegend from './Utils/TraversalLegend'
import ViewportGestures from './Utils/ViewportGestures'
import WorkstationControls from './Utils/WorkstationControls'

const diagnostics = {
    'Counters': {
        'Texture fetches': 907, 'Cells traversed': 901, 'Traces traversed': 902, 'Blocks traversed': 905,
        'MIP updates': 903, 'Maxima': 904, 'Volume fetches': 908, 'Distance fetches': 909,
    },
    'Winning sample': {
        'Depth': 453, 'Position': 454, 'Intensity': 455, 'Normal': 456, 'Gradient': 457,
        'Steepness': 458, 'Curvatures': 459, 'Terminated': 451, 'Update': 452,
    },
    'Ray': {
        'Discarded': 101, 'Direction': 102, 'Direction signs': 103, 'Step distance': 104,
        'Entry distance': 105, 'Exit distance': 106, 'Span': 107, 'Entry position': 108,
        'Exit position': 109, 'Dominant axis': 110, 'Quadrant': 111, 'Group': 112,
        'Reversed': 113, 'Phase': 114,
    },
    'Blocks': {
        'Step radius': 401, 'Empty': 402, 'Terminated': 403, 'Coordinates': 404,
        'Entry step': 405, 'Exit step': 406, 'Entry distance': 407, 'Exit distance': 408, 'Span': 409,
    },
    'Cells': {
        'Terminated': 202, 'Coordinates': 204, 'Exit step': 205, 'Entry distance': 206,
        'Exit distance': 207, 'Span': 208, 'Far distances': 209,
    },
    'Traces': {
        'Terminated': 302, 'Distance': 303, 'Position': 304, 'Value': 305,
    },
    'Cubic': { 'Maximize': 801, 'Coefficients': 802, 'Bernstein coefficients': 803, 'Argmax': 804, 'Maximum value': 805 },
}

const dimensions = vector => vector.toArray().join(' × ')
const millimeters = vector => vector.toArray().map(value => (1000 * value).toPrecision(4)).join(' × ') + ' mm'
const windowStep = 0.005

export default class GUI
{
    constructor(experience)
    {
        this.experience = experience
        this.viewer = experience.world.viewer
        this.elements = Object.fromEntries(Array.from(document.querySelectorAll('[id]'), node => [node.id, node]))
        const signal = experience.abort.signal
        this.listeners = { signal }
        this.qualityButtons = Array.from(document.querySelectorAll('[data-quality]'))
        this.spaceButtons = Array.from(document.querySelectorAll('[data-space]'))
        this.cubeButtons = Array.from(document.querySelectorAll('[data-cube-overlay]'))
        this.legend = new TraversalLegend(this.elements, this.viewer, signal, () => experience.invalidate())
        this.orientation = new OrientationCube(this.elements['orientation-cube'], (normal, up, pointer) => {
            experience.camera.alignPhysical(normal, up)
            if (pointer) experience.canvas.focus({ preventScroll: true })
        }, signal)
        this.rayGroup = new RayGroupCube(this.elements['ray-group-cube'], (direction, pointer) => {
            experience.camera.alignRayGroup(direction, experience.computes.volumeMap.dimensions)
            if (pointer) experience.canvas.focus({ preventScroll: true })
        }, signal)
        this.workstation = new WorkstationControls(experience, this.elements, this.legend)
        this.attachScans()
        this.attachNavigation()
        this.attachRendering()
        this.attachDisplay()
        this.attachOverlays()
        this.attachDiagnostics()
        this.syncAcceleration()
    }

    listen(element, event, listener)
    {
        const node = typeof element === 'string' ? this.elements[element] : element
        node.addEventListener(event, listener, this.listeners)
    }

    attachScans()
    {
        const { elements, experience } = this
        const file = elements['scan-file']
        this.listen('open-scan', 'click', () => file.click())
        this.listen(file, 'change', () => {
            if (file.files[0]) experience.loadLocal(file.files[0])
            file.value = ''
        })
        for (const button of this.qualityButtons)
            this.listen(button, 'click', () => experience.loadDemo(button.dataset.quality))
        this.listen('return-to-cta', 'click', () => experience.loadDemo('preview'))
        this.listen('retry-load', 'click', () => experience.loadDemo('preview'))
        this.listen('dismiss-load', 'click', () => {
            elements['load-status'].hidden = true
            this.setState('Scan ready', 'ready')
            experience.canvas.focus({ preventScroll: true })
        })
    }

    bindChoice(id, key)
    {
        this.listen(id, 'change', event => this.experience.configs.set(key, event.target.value))
    }

    bindCheck(id, key, inverted = false)
    {
        const input = this.elements[id]
        input.checked = this.experience.configs[key] !== inverted
        this.listen(input, 'change', () => this.experience.configs.set(key, input.checked !== inverted))
    }

    attachRendering()
    {
        const { elements, experience } = this
        this.bindChoice('traversal', 'marchingMethod')
        this.listen('skipping-enabled', 'change', event => experience.setSkipping(event.target.checked))
        for (const size of Configs.BlockSizes)
            elements['block-size'].add(new Option(`${size} × ${size} × ${size}`, size))
        for (const encoding of Configs.DistanceVariations)
        {
            const { x, y, z } = MAX_ENCODABLE_DISTANCES[encoding]
            elements['distance-encoding'].add(new Option(`${x} × ${y} × ${z}`, encoding))
        }
        const { blockSize, shadowMapMethod, shadowMapImplementation, distanceVariation, errorTolerance } = experience.configs
        elements['block-size'].value = blockSize
        elements['shadow-map-method'].value = shadowMapMethod
        elements['shadow-map-implementation'].value = shadowMapImplementation
        elements['distance-encoding'].value = distanceVariation
        elements['shadow-tolerance'].value = errorTolerance * 100
        for (const id of ['block-size', 'shadow-map-method', 'shadow-map-implementation', 'distance-encoding'])
            this.listen(id, 'change', () => this.syncAcceleration())
        this.listen('shadow-tolerance', 'input', () => this.syncAcceleration())
        this.listen('time-map', 'click', () => experience.timeAcceleration(this.draftMap))
    }

    attachNavigation()
    {
        const { experience } = this
        const { camera, canvas } = experience
        this.gestures = new ViewportGestures(experience)
        this.listen('fit-view', 'click', () => camera.fitView())
        this.listen('reset-view', 'click', () => camera.resetView())
        this.listen(canvas, 'keydown', event => {
            if (!experience.scan || event.defaultPrevented || event.ctrlKey || event.metaKey || event.altKey) return
            switch (event.key)
            {
                case 'Home': camera.fitView(); break
                case '=':
                case '+': camera.zoomBy(1.15); break
                case '-': camera.zoomBy(1 / 1.15); break
                default: return
            }
            event.preventDefault()
        })
        for (const button of this.spaceButtons)
            this.listen(button, 'click', () => experience.configs.set('coordinateSpace', button.dataset.space))
        for (const button of this.cubeButtons)
            this.listen(button, 'click', () => {
                const { cubeOverlay } = button.dataset
                experience.configs.set('cubeOverlay', experience.configs.cubeOverlay === cubeOverlay ? 'none' : cubeOverlay)
            })
    }

    attachWindow()
    {
        const { elements, experience } = this
        const { 'window-low': low, 'window-high': high, 'window-range': range } = elements
        const track = range.querySelector('.window-track')
        const shading = this.viewer.material.uniforms.u_shading.value
        const setWindow = (floor, ceiling) => {
            elements['window-low-value'].max = (ceiling - windowStep).toFixed(3)
            elements['window-high-value'].min = (floor + windowStep).toFixed(3)
            low.value = elements['window-low-value'].value = floor.toFixed(3)
            high.value = elements['window-high-value'].value = ceiling.toFixed(3)
            track.style.setProperty('--window-low', `${floor * 100}%`)
            track.style.setProperty('--window-high', `${ceiling * 100}%`)
            shading.window_low = floor
            shading.window_high = ceiling
            experience.invalidate()
        }
        const applyValue = (handle, number) => {
            const { window_low: floor, window_high: ceiling } = shading
            if (!Number.isFinite(number)) return setWindow(floor, ceiling)
            const value = Math.round(number / windowStep) * windowStep
            if (handle === low) setWindow(Number(Math.max(0, Math.min(ceiling - windowStep, value)).toFixed(3)), ceiling)
            else setWindow(floor, Number(Math.min(1, Math.max(floor + windowStep, value)).toFixed(3)))
        }
        for (const handle of [low, high])
        {
            this.listen(handle, 'input', () => applyValue(handle, handle.valueAsNumber))
            this.listen(handle.id + '-value', 'change', event => applyValue(handle, event.target.valueAsNumber))
        }
        const position = event => {
            const { left, width } = track.getBoundingClientRect()
            return (event.clientX - left) / width
        }
        let drag
        this.listen(range, 'pointerdown', event => {
            if (drag || !event.isPrimary || event.button !== 0 || low.matches(':disabled')) return
            event.preventDefault()
            const value = position(event)
            const midpoint = (low.valueAsNumber + high.valueAsNumber) / 2
            const handle = value < midpoint ? low : high
            drag = { pointerId: event.pointerId, handle }
            handle.focus({ preventScroll: true })
            applyValue(handle, value)
        })
        this.listen(document, 'pointermove', event => {
            if (event.pointerId !== drag?.pointerId) return
            if (event.buttons) applyValue(drag.handle, position(event))
            else drag = null
        })
        for (const eventName of ['pointerup', 'pointercancel'])
            this.listen(document, eventName, event => {
                if (event.pointerId === drag?.pointerId) drag = null
            })
        this.listen(window, 'blur', () => { drag = null })
    }

    attachDisplay()
    {
        const { elements, experience } = this
        for (const name of Configs.Colormaps) elements.palette.add(new Option(name[0].toUpperCase() + name.slice(1), name))
        elements.palette.value = experience.configs.colormap
        this.bindChoice('palette', 'colormap')
        this.attachWindow()
        this.listen('motion-quality', 'change', event => {
            experience.motionQuality = event.target.checked
            experience.invalidate()
        })
        this.listen('fps-toggle', 'click', () => {
            setMeasureFPS(!experience.measureFPS)
        })
        this.listen('render-details', 'toggle', event => {
            if (!event.target.open && experience.measureFPS) setMeasureFPS(false)
        })
        const setMeasureFPS = enabled => {
            experience.measureFPS = enabled
            elements['fps-toggle'].setAttribute('aria-pressed', String(enabled))
            experience.resetFPS()
            experience.invalidate()
        }
    }

    attachOverlays()
    {
        this.bindCheck('hide-projection', 'projectionVisible', true)
        this.bindCheck('volume-box', 'volumeBoxVisible')
        this.bindCheck('candidate-blocks', 'candidateBlocksVisible')
        this.bindCheck('show-ray', 'rayInspectionVisible')
    }

    attachDiagnostics()
    {
        const debug = this.viewer.material.uniforms.u_debug.value
        const { 'display-view': view, 'debug-enabled': enabled, 'debug-options': options,
            'debug-categories': categories, 'debug-variables': variables } = this.elements
        const groups = []
        const buttons = []
        let lastDiagnostic = 907
        const selectCategory = selected => {
            for (const { category, panel } of groups)
            {
                category.setAttribute('aria-pressed', String(category === selected))
                panel.hidden = category !== selected
            }
        }
        const setView = value => {
            if (value) lastDiagnostic = value
            enabled.checked = value !== 0
            options.hidden = !enabled.checked
            debug.option = value
            const preset = [...view.options].find(option => option.value === String(value))
            view.querySelector('[value="debug"]').hidden = Boolean(preset)
            view.value = preset?.value ?? 'debug'
            for (const { button, id } of buttons) button.setAttribute('aria-pressed', String(id === value))
            const group = groups.find(({ ids }) => ids.includes(value))
            if (group) selectCategory(group.category)
            this.experience.configs.set('debugEnabled', value !== 0)
        }
        for (const [index, [name, entries]] of Object.entries(diagnostics).entries())
        {
            const category = document.createElement('button')
            const panel = document.createElement('div')
            category.type = 'button'
            category.textContent = name
            category.id = `debug-category-${index}`
            panel.id = `debug-variables-${index}`
            panel.className = 'debug-variables'
            panel.setAttribute('role', 'group')
            panel.setAttribute('aria-labelledby', category.id)
            category.setAttribute('aria-controls', panel.id)
            categories.append(category)
            variables.append(panel)
            groups.push({ category, panel, ids: Object.values(entries) })
            this.listen(category, 'click', () => selectCategory(category))
            for (const [label, id] of Object.entries(entries))
            {
                const button = document.createElement('button')
                button.type = 'button'
                button.textContent = label
                button.dataset.view = id
                button.setAttribute('aria-pressed', 'false')
                panel.append(button)
                buttons.push({ button, id })
                this.listen(button, 'click', () => setView(id))
            }
        }
        selectCategory(groups[0].category)
        this.listen(enabled, 'change', () => setView(enabled.checked ? lastDiagnostic : 0))
        this.listen(view, 'change', () => setView(Number(view.value)))
    }

    get draftMap()
    {
        const elements = this.elements
        return {
            blockSize: Number(elements['block-size'].value),
            shadowMapMethod: elements['shadow-map-method'].value,
            shadowMapImplementation: elements['shadow-map-implementation'].value,
            distanceVariation: elements['distance-encoding'].value,
            errorTolerance: elements['shadow-tolerance'].valueAsNumber / 100,
        }
    }

    syncAcceleration()
    {
        const { elements, experience } = this
        const { configs, loading, scan } = experience
        elements['acceleration-fields'].disabled = Boolean(loading)
        elements['skipping-enabled'].checked = configs.skippingEnabled
        const valid = elements['shadow-tolerance'].validity.valid
        elements['time-map'].disabled = !scan || !valid
        const pending = Object.entries(this.draftMap).some(([key, value]) => configs[key] !== value)
        const status = pending ? 'Rebuild to apply changes.' :
            this.viewer.projectionClipped && configs.skippingEnabled ? 'Block skipping is paused while the view clips the scan.' : ''
        elements['map-state'].textContent = scan && !loading ? status : ''
    }

    setMapTiming(milliseconds)
    {
        this.elements['map-timing'].textContent = milliseconds == null ? '' : `${milliseconds.toFixed(1)} ms preprocessing`
    }

    syncViewer()
    {
        const { elements, experience } = this
        const { coordinateSpace, marchingMethod, cubeOverlay } = experience.configs
        for (const button of this.spaceButtons)
            button.setAttribute('aria-pressed', String(button.dataset.space === coordinateSpace))
        elements['volume-space'].textContent = {
            world: 'World (physical voxel spacing)',
            grid: 'Grid (unit voxel spacing)',
            texture: 'Texture (0–1 on each axis)',
        }[coordinateSpace]
        elements.traversal.value = marchingMethod
        this.syncCandidateStatus()
        const hasPatientOrientation = Boolean(experience.computes.volumeMap?.patientOrientation)
        elements['orientation-status'].hidden = hasPatientOrientation
        elements['cube-overlay-orientation'].disabled = !hasPatientOrientation
        elements['cube-overlay-ray-group'].disabled = false
        for (const button of this.cubeButtons)
            button.setAttribute('aria-pressed', String(!button.disabled && button.dataset.cubeOverlay === cubeOverlay))
        this.syncAcceleration()
    }

    syncCandidateStatus()
    {
        const { viewer } = this
        this.elements['candidate-status'].textContent = viewer.projectionClipped ? 'Unavailable during clipped projection.' :
            viewer.hasCandidateMap ? '' : 'Unavailable until a map has been built.'
    }

    updateViewport()
    {
        const { experience, viewer } = this
        const { cubeOverlay } = experience.configs
        if (this.projectionClipped !== viewer.projectionClipped)
        {
            this.projectionClipped = viewer.projectionClipped
            this.syncCandidateStatus()
            this.syncAcceleration()
        }
        const theme = document.documentElement.dataset.theme
        this.orientation.update(experience.camera.instance, experience.computes.volumeMap, cubeOverlay === 'orientation', theme)
        this.rayGroup.update(experience.camera.instance, viewer.material.uniforms.u_ray.value, cubeOverlay === 'ray-group', theme)
        this.legend.sync()
    }

    setState(message, state)
    {
        this.elements['viewer-state'].textContent = message
        this.elements['status-dot'].dataset.state = state
    }

    syncScanActions(loading)
    {
        const { experience, elements } = this
        elements['open-scan'].disabled = loading
        elements['return-to-cta'].disabled = loading || experience.scan?.id === 'preview'
        for (const button of this.qualityButtons)
        {
            button.disabled = loading
            button.setAttribute('aria-pressed', String(experience.scan?.id === button.dataset.quality))
        }
    }

    showLoading(title, message, acceleration = false)
    {
        const { elements, experience } = this
        this.syncScanActions(true)
        this.syncAcceleration()
        elements['load-status'].hidden = false
        elements['load-status'].classList.toggle('replacement', Boolean(experience.scan))
        elements['load-title'].textContent = title
        elements['load-message'].textContent = message
        elements['retry-load'].hidden = true
        elements['dismiss-load'].hidden = true
        elements['load-progress'].hidden = false
        elements['load-progress'].removeAttribute('value')
        this.setState(acceleration ? 'Rebuilding acceleration map' : 'Loading scan', 'loading')
    }

    updateLoadProgress(progress)
    {
        this.elements['load-progress'].value = progress
    }

    finishLoading(error, acceleration = false)
    {
        const { elements, experience } = this
        const hasScan = Boolean(experience.scan)
        this.syncScanActions(false)
        this.syncAcceleration()
        elements['load-progress'].hidden = true
        if (error)
        {
            elements['load-title'].textContent = acceleration ? 'Could not rebuild acceleration map' : 'Could not open scan'
            elements['load-message'].textContent = error.message
            elements['retry-load'].hidden = hasScan
            elements['dismiss-load'].hidden = !hasScan
            this.setState(acceleration ? 'Map rebuild failed' : hasScan ? 'Replacement failed' : 'Scan unavailable', 'error')
        }
        else
        {
            elements['load-status'].hidden = true
            this.setState('Scan ready', 'ready')
        }
    }

    showScan(scan, map)
    {
        const { elements } = this
        this.gestures.cancel()
        elements['scan-title'].textContent = scan.title
        elements['scan-description'].textContent = scan.local ? 'Local NIfTI' : 'Bundled CTA · ' + scan.label
        const readouts = {
            'source-grid': map.sourceDimensions.join(' × '),
            'render-grid': dimensions(map.dimensions),
            'voxel-spacing': millimeters(map.spacing),
        }
        for (const [id, value] of Object.entries(readouts)) elements[id].textContent = value
        elements['volume-name'].textContent = scan.title
        elements['volume-source-grid'].textContent = readouts['source-grid']
        elements['volume-render-grid'].textContent = readouts['render-grid']
        elements['volume-spacing'].textContent = readouts['voxel-spacing']
        elements['volume-size'].textContent = millimeters(map.size)
        this.setMapTiming()
        for (const id of ['window-fields', 'settings-fields', 'fit-view', 'reset-view',
            'capture-view', 'fullscreen-toggle', 'fps-toggle', 'open-volume-parameters'])
            elements[id].disabled = false
        for (const button of this.spaceButtons) button.disabled = false
        this.syncViewer()
    }

    updateBuffer(context, reduced)
    {
        const size = context.drawingBufferWidth + ' × ' + context.drawingBufferHeight
        this.elements['volume-buffer'].textContent = size
        this.elements['draw-buffer'].textContent = size + (reduced ? ' · Motion' : '')
    }

    updateFPS(text)
    {
        this.elements['fps-value'].textContent = text
    }
}
