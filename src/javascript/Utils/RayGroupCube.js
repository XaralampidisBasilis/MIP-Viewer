import { Matrix3, Quaternion, Vector3 } from 'three'
import { cubePalette } from './CubePalette'

const axes = ['X', 'Y', 'Z']
const axisColors = ['#ff7075', '#62dc89', '#6daaff']
const signs = [-1, 1]
const corners = [[0, 0], [1, 0], [1, 1], [0, 1]]
const size = 104
const halfSize = size / 2
const scale = 20
const arrowLength = 35

function facePoint(axis, side, u, v)
{
    const point = [0, 0, 0]
    point[axis] = side
    point[(axis + 1) % 3] = u
    point[(axis + 2) % 3] = v
    return point
}

function tracePolygon(path, points)
{
    path.moveTo(...points[0])
    for (let i = 1; i < points.length; i++) path.lineTo(...points[i])
    path.closePath()
}

function drawArrow(context, { angle, length, color, opacity }, start = 0)
{
    context.save()
    context.globalAlpha = opacity
    context.translate(halfSize, halfSize)
    context.rotate(angle)
    if (start > 0)
    {
        context.beginPath()
        context.rect(start, -3, length - start, 6)
        context.clip()
    }
    context.strokeStyle = color
    context.fillStyle = color
    context.lineWidth = 1.55
    context.beginPath()
    context.moveTo(0, 0)
    context.lineTo(length - 3, 0)
    context.stroke()
    context.beginPath()
    context.moveTo(length, 0)
    context.lineTo(length - 5, -2.6)
    context.lineTo(length - 5, 2.6)
    context.closePath()
    context.fill()
    context.restore()
}

export default class RayGroupCube
{
    constructor(canvas, align, signal)
    {
        this.canvas = canvas
        this.control = canvas.parentElement
        this.context = canvas.getContext('2d')
        this.context?.scale(canvas.width / size, canvas.height / size)
        this.rotation = new Quaternion()
        this.view = new Matrix3()
        this.faces = axes.map((_, axis) => signs.map(side => signs.flatMap(u => signs.map(v => {
            const points = corners.map(([a, b]) => facePoint(axis, side, a * u, b * v))
            const center = facePoint(axis, side, u / 2, v / 2)
            const viewSide = new Vector3().fromArray(center)
            // The near face marks the ray's entry. Its direction points into the cube.
            const label = axes.map((name, index) => `${center[index] > 0 ? '−' : '+'}${name}`).join(' ')
            const button = document.createElement('button')
            button.type = 'button'
            button.hidden = true
            button.title = `View along ${label} (${axes[axis]} dominant)`
            button.setAttribute('aria-label', button.title)
            button.setAttribute('aria-pressed', 'false')
            button.addEventListener('click', event => {
                if (!button.hidden && !this.control.hidden) align(viewSide, event.detail > 0)
            }, { signal })
            this.control.append(button)
            return { points, button }
        }))))
    }

    update(camera, ray, visible, theme)
    {
        const { canvas, context } = this
        canvas.hidden = !visible || !context
        this.control.hidden = canvas.hidden
        if (canvas.hidden) return

        const { dominant_axis: dominant, group_index: group, reverse, sign_direction: classifiedSigns } = ray
        const groupChanged = this.group !== group || this.reverse !== reverse
        const palette = cubePalette(theme)
        if (!groupChanged && this.palette === palette && this.rotation.equals(camera.quaternion)) return
        this.palette = palette
        this.rotation.copy(camera.quaternion)
        const view = this.view.setFromMatrix4(camera.matrixWorldInverse).elements

        if (groupChanged)
        {
            this.group = group
            this.reverse = reverse
            // Select the entry quadrant opposite the unreversed ray direction.
            const towardCamera = reverse ? 1 : -1
            const u = classifiedSigns.getComponent((dominant + 1) % 3) * towardCamera
            const v = classifiedSigns.getComponent((dominant + 2) % 3) * towardCamera
            this.active?.button.setAttribute('aria-pressed', 'false')
            this.active = this.faces[dominant][Number(towardCamera > 0)][2 * Number(u > 0) + Number(v > 0)]
            this.active.button.setAttribute('aria-pressed', 'true')
        }

        const project = ([x, y, z]) => [
            halfSize + scale * (view[0] * x + view[3] * y + view[6] * z),
            halfSize - scale * (view[1] * x + view[4] * y + view[7] * z),
        ]
        context.clearRect(0, 0, size, size)
        context.lineJoin = 'round'
        const arrows = []
        for (let axis = 0; axis < axes.length; axis++)
        {
            const offset = 3 * axis
            const x = view[offset]
            const y = -view[offset + 1]
            const length = arrowLength * Math.hypot(x, y)
            if (length <= 5) continue
            const arrow = {
                label: axes[axis], color: axisColors[axis], angle: Math.atan2(y, x), length,
                opacity: Math.min(1, (length - 5) / 10),
                front: view[offset + 2] > 0,
            }
            arrows.push(arrow)
        }

        const outsideCube = new Path2D()
        outsideCube.rect(0, 0, size, size)
        context.lineWidth = 1.05
        context.strokeStyle = palette.outline
        let activePolygon
        for (const [axis, sides] of this.faces.entries())
        {
            context.fillStyle = palette.faces[axis]
            const facing = view[3 * axis + 2]
            for (const [side, quadrants] of sides.entries())
            {
                const front = Math.abs(facing) >= 1e-4 && side === Number(facing > 0)
                for (const quadrant of quadrants)
                {
                    const active = quadrant === this.active
                    const { button } = quadrant
                    button.hidden = !front && !active
                    if (button.hidden) continue
                    const points = quadrant.points.map(project)
                    tracePolygon(outsideCube, points)
                    button.style.clipPath = `polygon(${points.map(([x, y]) => `${x / size * 100}% ${y / size * 100}%`).join(', ')})`
                    if (active)
                    {
                        activePolygon = points
                        continue
                    }
                    context.beginPath()
                    tracePolygon(context, points)
                    context.fill()
                    context.stroke()
                }
            }
        }

        context.beginPath()
        tracePolygon(context, activePolygon)
        context.fillStyle = '#f2b75f'
        context.fill()
        context.lineWidth = 1.35
        context.strokeStyle = '#ffd38a'
        context.stroke()

        // Hide rear axes inside the silhouette, including through translucent faces.
        context.save()
        context.clip(outsideCube, 'evenodd')
        for (const arrow of arrows)
        {
            if (!arrow.front) drawArrow(context, arrow)
        }
        context.restore()

        for (const arrow of arrows)
        {
            // Draw only the portion past the face where the axis emerges.
            if (arrow.front) drawArrow(context, arrow, arrow.length * scale / arrowLength)
        }

        context.textAlign = 'center'
        context.textBaseline = 'middle'
        context.font = '700 10px system-ui'
        for (const { label, length, angle, color, opacity } of arrows)
        {
            const labelX = halfSize + (length + 6.5) * Math.cos(angle)
            const labelY = halfSize + (length + 6.5) * Math.sin(angle)
            context.globalAlpha = opacity
            context.lineWidth = 2
            context.strokeStyle = '#211d20'
            context.fillStyle = color
            context.strokeText(label, labelX, labelY)
            context.fillText(label, labelX, labelY)
        }
        context.globalAlpha = 1
    }
}
