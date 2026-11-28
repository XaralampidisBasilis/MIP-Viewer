import { BufferGeometry, CanvasTexture, Color, Group, Points, PointsMaterial, SRGBColorSpace, Vector2 } from 'three'
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js'
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js'
import { LineMaterial } from 'three/addons/lines/LineMaterial.js'
import RayCapture from './RayCapture'

const chooseRay = 'Select ray, then click the viewport. Orbit to inspect the path from the side.'
const rayColor = '#ffffff'
const markerOutline = '#371f2a'
const skipColor = '#53c9f4'
const candidateColor = '#ffbd57'
const pathColors = new Map([rayColor, candidateColor, skipColor].map(color => [color, new Color(color).toArray()]))
const boundaryTolerance = 1e-5 // In render-grid units.
const boxEdges = [[0, 1], [0, 2], [0, 4], [1, 3], [1, 5], [2, 3],
    [2, 6], [3, 7], [4, 5], [4, 6], [5, 7], [6, 7]]

function appendBlockBox(positions, coords, blockSize, dimensions)
{
    const lo = coords.map(value => Math.max(0, value * blockSize - 0.5))
    const hi = coords.map((value, axis) => Math.min(dimensions[axis], (value + 1) * blockSize - 0.5))
    if (lo.some((value, axis) => value >= hi[axis])) return

    const corners = Array.from({ length: 8 }, (_, corner) => lo.map((value, axis) =>
        ((corner & (1 << axis) ? hi[axis] : value) / dimensions[axis]) - 0.5))
    for (const [a, b] of boxEdges) positions.push(...corners[a], ...corners[b])
}

function appendShadowedOutline(positions, event, ray, blockSize, dimensions, mapDimensions, useBox)
{
    const coords = Array.from(event.coords)
    if (coords.some((value, axis) => value < 0 || value >= mapDimensions[axis])) return

    const axis = ray.dominantAxis
    const signs = ray.signs.toArray()
    const remaining = coords.map((value, i) => signs[i] > 0 ? mapDimensions[i] - 1 - value : value)
    const layers = Math.min(event.detail, remaining[axis] + 1)
    if (layers < 1) return

    const [u, v] = [0, 1, 2].filter(i => i !== axis)
    // Work in unsigned offsets from the sampled block's near corner. Map them
    // back to the frozen octant and clip the half-voxel planes to the volume.
    const point = (offsets) => {
        const result = []
        for (const [offset, i] of [u, v, axis].entries())
        {
            const plane = coords[i] + Number(signs[i] < 0) + signs[i] * offsets[offset]
            const grid = Math.max(0, Math.min(dimensions[i], plane * blockSize - 0.5))
            result[i] = grid / dimensions[i] - 0.5
        }
        return result
    }
    const edge = (from, to) => {
        const a = point(from), b = point(to)
        if (a.some((value, i) => value !== b[i])) positions.push(...a, ...b)
    }
    const cap = (width, height, depth) => {
        edge([0, 0, depth], [width, 0, depth])
        edge([width, 0, depth], [width, height, depth])
        edge([width, height, depth], [0, height, depth])
        edge([0, height, depth], [0, 0, depth])
    }

    // The extended directional pass searches transverse offsets up to the dominant step.
    // Radius r therefore proves a stepped region through layer r - 1 in the frozen octant.
    const maxWidth = remaining[u] + 1
    const maxHeight = remaining[v] + 1
    const farWidth = Math.min(layers, maxWidth)
    const farHeight = Math.min(layers, maxHeight)
    if (useBox)
    {
        cap(farWidth, farHeight, 0)
        cap(farWidth, farHeight, layers)
        for (const [x, y] of [[0, 0], [farWidth, 0], [0, farHeight], [farWidth, farHeight]])
            edge([x, y, 0], [x, y, layers])
        return
    }

    const lastGrowth = Math.max(remaining[u], remaining[v])
    cap(1, 1, 0)
    cap(farWidth, farHeight, layers)
    edge([0, 0, 0], [0, 0, layers])
    for (let layer = 0; layer < Math.min(layers, lastGrowth + 1); layer++)
    {
        const next = layer + 1
        const width = Math.min(next, maxWidth)
        const height = Math.min(next, maxHeight)
        // A corner runs continuously along the axis once its dimensions stop growing.
        if (layer < maxWidth) edge([width, 0, layer], [width, 0, width === maxWidth ? layers : next])
        if (layer < maxHeight) edge([0, height, layer], [0, height, height === maxHeight ? layers : next])
        edge([width, height, layer], [width, height, layer === lastGrowth ? layers : next])
        if (next === layers || layer === lastGrowth) break

        // Draw the exposed step's perimeter. The overlapping portions of the
        // two cross sections are coplanar and need no line between them.
        const wider = Math.min(next + 1, maxWidth)
        const taller = Math.min(next + 1, maxHeight)
        edge([width, 0, next], [wider, 0, next])
        edge([0, height, next], [0, taller, next])
        if (wider > width) edge([width, 0, next], [width, height, next])
        if (taller > height) edge([0, height, next], [width, height, next])
        edge([wider, wider === width ? height : 0, next], [wider, taller, next])
        edge([taller === height ? width : 0, taller, next], [wider, taller, next])
    }
}

function formatPeak(ray)
{
    return ray.peak.toFixed(6)
}

function drawProfile(canvas, profile, ray)
{
    const context = canvas.getContext('2d')
    if (!context) throw new Error('Could not draw the ray intensity profile.')
    const { values, start, end } = profile
    const { width, height } = canvas
    const left = 42, right = width - 12, top = 18, bottom = height - 20
    const x = depth => end > start ? left + (depth - start) / (end - start) * (right - left) : left
    const y = value => bottom - Math.max(0, Math.min(1, value)) * (bottom - top)
    context.clearRect(0, 0, width, height)
    context.font = '19px system-ui'
    context.textBaseline = 'middle'
    context.fillStyle = '#dfd7dd'
    for (const label of [0, 0.5, 1]) context.fillText(label, 3, y(label))

    context.save()
    context.beginPath()
    context.rect(left, top, right - left, bottom - top)
    context.clip()
    context.fillStyle = 'rgba(83, 201, 244, .25)'
    for (const visit of ray.blockVisits)
    {
        if (!visit.shadowed || visit.end <= visit.start) continue
        const a = x(ray.sweepDistanceAt(visit.start)), b = x(ray.sweepDistanceAt(visit.end))
        context.fillRect(a, top, b - a, bottom - top)
    }
    context.strokeStyle = '#d9dfd7'
    context.lineWidth = 3
    context.beginPath()
    values.forEach((value, index) => {
        const px = left + index / (values.length - 1) * (right - left)
        context.lineTo(px, Math.max(top + 2, Math.min(bottom - 2, y(value))))
    })
    context.stroke()
    context.restore()

    context.strokeStyle = '#79717a'
    context.lineWidth = 1
    context.strokeRect(left, top, right - left, bottom - top)
    if (ray.winner)
    {
        const peakX = Math.min(right, Math.max(left, x(ray.winnerSweepDistance)))
        const peakY = y(ray.peak)
        context.fillStyle = '#ff88a1'
        context.strokeStyle = '#381f2b'
        context.lineWidth = 2
        context.beginPath()
        context.arc(peakX, peakY, 7, 0, Math.PI * 2)
        context.fill()
        context.stroke()
        return { x: peakX / width, y: peakY / height }
    }
    return null
}

export default class RayTraversalOverlay
{
    constructor(experience)
    {
        this.experience = experience
        this.viewer = experience.world.viewer
        this.elements = experience.gui.elements
        this.capture = new RayCapture(this.viewer)
        this.group = new Group()
        this.group.visible = false
        this.viewer.mesh.add(this.group)
        const { canvas, abort } = experience
        const { 'select-ray': select, 'clear-ray': clear, 'toggle-ray-results': toggle } = this.elements
        const options = { signal: abort.signal }
        const { 'profile-mip-point': point, 'profile-mip-details': details } = this.elements
        point.addEventListener('pointerenter', event => {
            if (event.pointerType === 'mouse' && !this.peakDetailsPinned) this.setPeakDetails(true)
        }, options)
        point.addEventListener('pointerleave', () => {
            if (!this.peakDetailsPinned) this.setPeakDetails(false)
        }, options)
        point.addEventListener('click', () => {
            const pinned = !this.peakDetailsPinned
            this.setPeakDetails(pinned, pinned)
        }, options)
        point.addEventListener('keydown', event => {
            if (event.key !== 'Escape' || details.hidden) return
            event.preventDefault()
            this.setPeakDetails(false)
        }, options)
        document.addEventListener('pointerdown', event => {
            if (!details.hidden && !point.contains(event.target) && !details.contains(event.target))
                this.setPeakDetails(false)
        }, options)

        select.addEventListener('click', () => this.setSelecting(!this.selecting), options)
        clear.addEventListener('click', () => {
            this.clear()
            select.focus()
        }, options)
        toggle.addEventListener('click', () => this.setResultsExpanded(toggle.getAttribute('aria-expanded') === 'false'), options)
        this.elements['skipped-region-shape'].addEventListener('change', () => {
            if (this.dirty || this.result?.state !== 1) return
            this.clearGeometry()
            this.drawGeometry(this.result)
            this.experience.invalidate()
        }, options)
        canvas.addEventListener('pointerdown', event => {
            if (!this.selecting || !event.isPrimary || event.button !== 0 || this.experience.loading) return
            event.preventDefault()
            event.stopImmediatePropagation()
            this.select(event.clientX, event.clientY)
        }, { ...options, capture: true })
        canvas.addEventListener('keydown', event => {
            if (!this.selecting || event.key !== 'Enter' || this.experience.loading) return
            event.preventDefault()
            const rect = canvas.getBoundingClientRect()
            this.select(rect.left + rect.width / 2, rect.top + rect.height / 2)
        }, options)
        document.addEventListener('keydown', event => {
            if (event.key !== 'Escape' || event.defaultPrevented || !this.selecting) return
            event.preventDefault()
            this.setSelecting(false)
            select.focus()
        }, options)
        this.clear()
    }

    setSelecting(selecting)
    {
        if (selecting && this.experience.loading) return
        const select = this.elements['select-ray']
        this.selecting = selecting
        select.textContent = selecting ? 'Cancel selection' : 'Select ray'
        select.setAttribute('aria-pressed', String(selecting))
        this.experience.canvas.classList.toggle('ray-selecting', selecting)
        this.setStatus()
        if (selecting) this.experience.canvas.focus({ preventScroll: true })
    }

    setStatus()
    {
        this.elements['ray-inspection-status'].textContent = this.selecting ? 'Click the viewport or press Enter. Escape cancels.' : this.status
    }

    select(clientX, clientY)
    {
        const { canvas } = this.experience
        this.experience.camera.interruptAlignment()
        const bounds = canvas.getBoundingClientRect()
        const resolution = this.viewer.material.uniforms.u_transform.value.resolution
        const x = Math.min(resolution.x - 1, Math.max(0, Math.floor((clientX - bounds.left) * resolution.x / bounds.width)))
        const top = Math.min(resolution.y - 1, Math.max(0, Math.floor((clientY - bounds.top) * resolution.y / bounds.height)))
        this.selection = this.capture.freeze(new Vector2(x + 0.5, resolution.y - top - 0.5))
        this.setResultsExpanded(true)
        this.setSelecting(false)
        this.dirty = true
        this.experience.invalidate()
    }

    sync(recapture = false)
    {
        const enabled = this.experience.configs.rayInspectionVisible
        this.elements['ray-inspection'].hidden = !enabled
        this.elements['ray-results'].hidden = !enabled || this.result?.state !== 1
        this.group.visible = enabled
        if (!enabled && this.selecting) this.setSelecting(false)
        if (recapture && this.selection) this.dirty = true
    }

    setResultsExpanded(expanded)
    {
        const { 'ray-results': dock, 'ray-results-body': body, 'toggle-ray-results': toggle } = this.elements
        const label = expanded ? 'Collapse ray results' : 'Expand ray results'
        dock.classList.toggle('is-collapsed', !expanded)
        body.hidden = !expanded
        toggle.setAttribute('aria-expanded', String(expanded))
        toggle.setAttribute('aria-label', label)
        toggle.title = label
        toggle.textContent = expanded ? '▸' : '◂'
        if (!expanded) this.setPeakDetails(false)
    }

    update()
    {
        if (!this.dirty || !this.group.visible || !this.selection || this.experience.loading) return
        this.dirty = false
        this.resetDisplay()
        this.elements['clear-ray'].disabled = false
        try
        {
            this.result = this.capture.capture(this.selection)
            if (this.result.state === 1)
            {
                this.drawGeometry(this.result)
                this.showSummary(this.result)
                try
                {
                    this.showProfile(this.capture.profile(this.result))
                }
                catch (error)
                {
                    const message = this.elements['ray-profile-unavailable']
                    const reason = error.message || 'Could not sample the ray intensity profile.'
                    message.textContent = this.result.winner ? `${reason} MIP value ${formatPeak(this.result)}` : reason
                    message.hidden = false
                }
            }
            else this.status = 'The selected ray misses the volume.'
        }
        catch (error)
        {
            this.resetDisplay()
            this.status = error.message || 'Could not inspect the selected ray.'
        }
        this.setStatus()
        this.sync()
    }

    drawGeometry(ray)
    {
        const { dimensions } = this.viewer.computes.volumeMap
        const local = position => position.divide(dimensions).addScalar(-0.5)
        const at = distance => local(ray.pointAt(distance))
        const shadowedOutlines = [], candidateBoxes = [], spans = []
        const intersections = new Set()
        const visited = new Set()
        const blockSize = this.viewer.material.defines.BLOCK_SIZE
        const gridSize = dimensions.toArray()
        const mapDimensions = this.viewer.computes.distanceMap?.dimensions.toArray()
        const useBox = this.elements['skipped-region-shape'].value === 'box'
        const addSpan = (start, end, color) => {
            if (end <= start) return
            const previous = spans.at(-1)
            if (previous?.color === color && previous.end === start) previous.end = end
            else spans.push({ start, end, color })
        }
        // Join nearly coincident edges and draw each stretch once. White fills any
        // portion of the ray that has no captured block classification.
        let covered = ray.start
        for (const visit of ray.blockVisits)
        {
            if (visit.end <= visit.start) continue
            const start = visit.start <= covered + boundaryTolerance ? covered : visit.start
            const end = visit.end >= ray.end - boundaryTolerance ? ray.end : visit.end
            if (end <= start) continue
            addSpan(covered, start, rayColor)
            addSpan(start, end, visit.shadowed ? skipColor : candidateColor)
            covered = end
            if (start !== ray.start) intersections.add(start)
            if (end !== ray.end) intersections.add(end)

            if (visit.shadowed)
            {
                if (mapDimensions) appendShadowedOutline(shadowedOutlines, visit, ray, blockSize, gridSize, mapDimensions, useBox)
            }
            else
            {
                const key = visit.coords.join(',')
                if (visited.has(key)) continue
                visited.add(key)
                appendBlockBox(candidateBoxes, visit.coords, blockSize, gridSize)
            }
        }
        addSpan(covered, ray.end, rayColor)

        const path = [], colors = []
        for (const { start, end, color } of spans)
        {
            path.push(...at(start), ...at(end))
            const rgb = pathColors.get(color)
            colors.push(...rgb, ...rgb)
        }

        this.addLines(shadowedOutlines, skipColor, 1.5, 3, 0.8)
        this.addLines(candidateBoxes, candidateColor, 1.4, 3)
        this.addLines(path, rayColor, 2, 4, 1, colors)
        const points = Array.from(intersections, at)
        this.addPoints(points, '#211d20', 8, 5)
        this.addPoints(points, rayColor, 5, 6)
        const start = at(ray.start)
        const end = at(ray.end)
        this.addMarker([start, end], rayColor, 10, 7)
        if (ray.winner) this.addMarker([local(ray.winner.clone())], '#ff88a1', 10, 9)
        this.addEndpointLabel(start, 'Start', -16)
        this.addEndpointLabel(end, 'End', 16)
    }

    showSummary(ray)
    {
        const elements = this.elements
        elements['ray-cells'].textContent = ray.cells
        elements['ray-traces'].textContent = ray.traces
        elements['ray-blocks'].textContent = ray.blocks
        elements['ray-fetches'].textContent = ray.fetches
        elements['ray-skipped-blocks'].textContent = ray.skips
        elements['ray-candidate-count'].textContent = ray.blocks - ray.skips
        const notes = []
        if (!ray.winner) notes.push('No positive winner was found.')
        else if (ray.tied) notes.push('Equal maxima were found along this ray.')
        if (ray.blockVisits.length < ray.blockVisitCount)
            notes.push(`Showing ${ray.blockVisits.length} of ${ray.blockVisitCount} block visits. MIP value and counts cover the full march.`)
        this.status = notes.join(' ')
    }

    addLines(positions, color, linewidth, order, opacity = 0.9, colors)
    {
        if (!positions.length) return
        const geometry = new LineSegmentsGeometry().setPositions(positions)
        if (colors) geometry.setColors(colors)
        const material = new LineMaterial({
            color, linewidth, vertexColors: Boolean(colors), transparent: true, opacity, depthTest: false, depthWrite: false,
        })
        const lines = new LineSegments2(geometry, material)
        lines.renderOrder = order
        this.group.add(lines)
    }

    addMarker(positions, color, size, order)
    {
        this.addPoints(positions, markerOutline, size + 4, order)
        this.addPoints(positions, color, size, order + 1)
    }

    addPoints(positions, color, size, order)
    {
        if (!positions.length) return
        const material = new PointsMaterial({ color, size, sizeAttenuation: false, transparent: true, depthTest: false, depthWrite: false })
        material.onBeforeCompile = shader => {
            shader.fragmentShader = shader.fragmentShader.replace('#include <alphatest_fragment>', `
                float radius = length(gl_PointCoord - vec2(0.5));
                diffuseColor.a *= 1.0 - smoothstep(0.5 - fwidth(radius), 0.5, radius);
                #include <alphatest_fragment>
            `)
        }
        const points = new Points(new BufferGeometry().setFromPoints(positions), material)
        points.renderOrder = order
        this.group.add(points)
    }

    addEndpointLabel(position, text, offsetY)
    {
        const size = 64
        const canvas = document.createElement('canvas')
        canvas.width = canvas.height = size * 2
        const context = canvas.getContext('2d')
        if (!context) return
        context.scale(2, 2)
        context.font = '600 13px system-ui'
        context.textAlign = 'center'
        context.textBaseline = 'middle'
        context.lineWidth = 3
        context.lineJoin = 'round'
        context.strokeStyle = markerOutline
        context.fillStyle = rayColor
        context.strokeText(text, size / 2, size / 2 + offsetY)
        context.fillText(text, size / 2, size / 2 + offsetY)
        const map = new CanvasTexture(canvas)
        map.colorSpace = SRGBColorSpace
        const material = new PointsMaterial({ map, size, sizeAttenuation: false, transparent: true, depthTest: false, depthWrite: false })
        const label = new Points(new BufferGeometry().setFromPoints([position]), material)
        label.renderOrder = 11
        this.group.add(label)
    }

    showProfile(profile)
    {
        const elements = this.elements
        const peak = drawProfile(elements['ray-profile'], profile, this.result)
        elements['profile-mip-point'].hidden = !peak
        if (peak)
        {
            const chart = elements['profile-chart']
            chart.style.setProperty('--peak-x', `${peak.x * 100}%`)
            chart.style.setProperty('--peak-y', `${peak.y * 100}%`)
            chart.classList.toggle('details-below', peak.y < 0.3)
            elements['profile-mip-details'].textContent = formatPeak(this.result)
        }
        elements['profile-panel'].hidden = false
        elements['profile-start'].textContent = `Start ${profile.start.toFixed(2)}`
        elements['profile-end'].textContent = `End ${profile.end.toFixed(2)}`
        this.profile = profile
    }

    setPeakDetails(open, pinned = false)
    {
        this.peakDetailsPinned = pinned
        this.elements['profile-mip-details'].hidden = !open
        this.elements['profile-mip-point'].setAttribute('aria-expanded', String(open))
    }

    clearGeometry()
    {
        for (const child of [...this.group.children])
        {
            child.geometry.dispose()
            child.material.map?.dispose()
            child.material.dispose()
            this.group.remove(child)
        }
    }

    resetDisplay()
    {
        this.clearGeometry()
        this.result = null
        this.profile = null
        this.setPeakDetails(false)
        this.elements['profile-mip-point'].hidden = true
        this.elements['profile-panel'].hidden = true
        this.elements['ray-profile-unavailable'].hidden = true
    }

    clear(replaceScan = false)
    {
        this.resetDisplay()
        this.selection = null
        this.dirty = false
        this.status = chooseRay
        this.elements['clear-ray'].disabled = true
        this.setSelecting(false)
        this.sync()
        if (replaceScan) this.capture.destroy()
        this.experience.invalidate()
    }

    destroy()
    {
        this.resetDisplay()
        this.capture.destroy()
        this.group.removeFromParent()
    }
}
