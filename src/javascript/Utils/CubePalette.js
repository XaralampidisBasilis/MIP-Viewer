const lightPalette = {
    faces: ['#3b383b', '#484549', '#575357'],
    outline: '#302d30',
    label: '#dad4d8',
}

const darkPalette = {
    faces: ['rgba(151,164,180,.14)', 'rgba(151,164,180,.22)', 'rgba(151,164,180,.33)'],
    outline: 'rgba(166,180,196,.23)',
    label: '#c8d1dc',
}

export function cubePalette(theme)
{
    return theme === 'dark' ? darkPalette : lightPalette
}
