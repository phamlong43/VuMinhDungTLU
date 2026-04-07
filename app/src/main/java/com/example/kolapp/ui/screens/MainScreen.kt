package com.example.kolapp.ui.screens

import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.spring
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.interaction.MutableInteractionSource
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import coil.compose.AsyncImage
import coil.decode.SvgDecoder
import coil.request.ImageRequest
import kotlinx.coroutines.launch

data class TabItem(
    val title: String,
    val iconResId: Int
)

@Composable
fun MainScreen() {
    var selectedTabIndex by remember { mutableIntStateOf(0) }

    val tabs = listOf(
        TabItem("Hội thoại", com.example.kolapp.R.raw.ic_hoithoai),
        TabItem("Kỹ năng", com.example.kolapp.R.raw.ic_kynang),
        TabItem("AI", com.example.kolapp.R.raw.ic_ai),
        TabItem("Thông báo", com.example.kolapp.R.raw.ic_thongbao),
        TabItem("Cài đặt", com.example.kolapp.R.raw.ic_caidat)
    )

    val indicatorPosition = remember { Animatable(0f) }
    val scope = rememberCoroutineScope()

    LaunchedEffect(selectedTabIndex) {
        scope.launch {
            indicatorPosition.animateTo(
                targetValue = selectedTabIndex.toFloat(),
                animationSpec = spring(
                    dampingRatio = 0.8f,
                    stiffness = 300f
                )
            )
        }
    }

    Box(modifier = Modifier.fillMaxSize()) {
        Column(modifier = Modifier.fillMaxSize()) {
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
            ) {
                when (selectedTabIndex) {
                    0 -> ContentScreen("Hội thoại")
                    1 -> ContentScreen("Kỹ năng")
                    2 -> ContentScreen("AI")
                    3 -> ContentScreen("Thông báo")
                    4 -> ContentScreen("Cài đặt")
                }
            }

            TabBar(
                tabs = tabs,
                selectedIndex = selectedTabIndex,
                indicatorPosition = indicatorPosition.value,
                onTabSelected = { selectedTabIndex = it }
            )
        }
    }
}

@Composable
fun ContentScreen(title: String) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(Color.White),
        contentAlignment = Alignment.Center
    ) {
        Text(
            text = title,
            fontSize = 24.sp,
            fontWeight = FontWeight.Bold
        )
    }
}

@Composable
fun TabBar(
    tabs: List<TabItem>,
    selectedIndex: Int,
    indicatorPosition: Float,
    onTabSelected: (Int) -> Unit
) {
    val tabWidth = 72.dp
    val startPadding = 16.dp

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .height(80.dp)
    ) {
        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .height(80.dp)
        ) {
            val curveDepth = 40.dp.toPx()
            val curveWidth = 76.dp.toPx()
            val shoulder = 40.dp.toPx()
            val tabWidthPx = tabWidth.toPx()
            val startPaddingPx = startPadding.toPx()
            val centerX = startPaddingPx + (indicatorPosition * tabWidthPx) + (tabWidthPx / 2f)
            val notchLeft = centerX - curveWidth / 2f
            val notchRight = centerX + curveWidth / 2f

            val path = Path().apply {
                moveTo(0f, size.height)
                lineTo(0f, 0f)
                lineTo(notchLeft - shoulder, 0f)

                // Shoulder curve: ease into the dip instead of dropping immediately.
                cubicTo(
                    notchLeft - shoulder * 0.55f, 0f,
                    notchLeft - shoulder * 0.15f, curveDepth * 0.45f,
                    notchLeft, curveDepth
                )

                // Main dip under the floating indicator.
                cubicTo(
                    centerX - curveWidth * 0.22f, curveDepth * 2f,
                    centerX + curveWidth * 0.22f, curveDepth * 2f,
                    notchRight, curveDepth
                )

                // Shoulder curve out of the dip.
                cubicTo(
                    notchRight + shoulder * 0.45f, curveDepth * 0f,
                    notchRight + shoulder * 0.05f, curveDepth * 0.85f,
                    notchRight + shoulder , 0f
                )

                lineTo(size.width, 0f)
                lineTo(size.width, size.height)
                close()
            }
            drawPath(path, Color(0xFFEE0033))
        }

        Box(
            modifier = Modifier
                .offset(x = startPadding + (indicatorPosition * 72).dp)
                .width(tabWidth)
                .padding(horizontal = 11.dp)
                .size(50.dp),
            contentAlignment = Alignment.Center
        ) {
            // Phần lõm đỏ thẫm bên trong
            Box(
                modifier = Modifier
                    .size(30.dp)
                    .clip(RoundedCornerShape(15.dp))
                    .background(Color(0xFFAA0022))
            )

            // Icon màu trắng bên trong phần lõm
            val context = LocalContext.current
            val selectedTab = tabs.getOrNull(selectedIndex)
            selectedTab?.let { tab ->
                AsyncImage(
                    model = ImageRequest.Builder(context)
                        .data(tab.iconResId)
                        .decoderFactory { result, options, _ ->
                            SvgDecoder(result.source, options)
                        }
                        .build(),
                    contentDescription = tab.title,
                    modifier = Modifier.size(20.dp),
                    contentScale = ContentScale.Fit,
                    colorFilter = androidx.compose.ui.graphics.ColorFilter.tint(Color.White)
                )
            }
        }

        Row(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp),
            horizontalArrangement = Arrangement.SpaceEvenly,
            verticalAlignment = Alignment.CenterVertically
        ) {
            tabs.forEachIndexed { index, tab ->
                TabItem(
                    tab = tab,
                    isSelected = index == selectedIndex,
                    onClick = { onTabSelected(index) }
                )
            }
        }
    }
}

@Composable
fun TabItem(
    tab: TabItem,
    isSelected: Boolean,
    onClick: () -> Unit
) {
    val context = LocalContext.current
    val textColor = if (isSelected) Color(0xFFEE0033) else Color(0xFF888888)

    Column(
        modifier = Modifier
            .clickable(
                interactionSource = remember { MutableInteractionSource() },
                indication = null,
                onClick = onClick
            )
            .padding(8.dp)
            .width(72.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Box(
            modifier = Modifier
                .size(28.dp),
            contentAlignment = Alignment.Center
        ) {
            AsyncImage(
                model = ImageRequest.Builder(context)
                    .data(tab.iconResId)
                    .decoderFactory { result, options, _ ->
                        SvgDecoder(result.source, options)
                    }
                    .build(),
                contentDescription = tab.title,
                modifier = Modifier.fillMaxSize(),
                contentScale = ContentScale.Fit,
                alpha = if (isSelected) 1f else 0.6f
            )
        }
        Text(
            text = tab.title,
            fontSize = 10.sp,
            fontWeight = if (isSelected) FontWeight.Bold else FontWeight.Normal,
            color = textColor
        )
    }
}