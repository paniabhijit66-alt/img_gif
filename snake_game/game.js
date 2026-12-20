const canvas = document.getElementById("game");
const context = canvas.getContext("2d");
const scoreElement = document.getElementById("score");
const bestElement = document.getElementById("best");
const overlay = document.getElementById("overlay");
const overlayEyebrow = document.getElementById("overlayEyebrow");
const overlayTitle = document.getElementById("overlayTitle");
const overlayText = document.getElementById("overlayText");
const startButton = document.getElementById("startButton");
const pauseButton = document.getElementById("pauseButton");
const pauseIcon = document.getElementById("pauseIcon");
const pauseLabel = document.getElementById("pauseLabel");
const restartButton = document.getElementById("restartButton");

const gridSize = 24;
const cellSize = canvas.width / gridSize;

let snake;
let fruit;
let direction;
let queuedDirection;
let score;
let best = Number(localStorage.getItem("snake-best") || 0);
let state = "ready";
let timer = null;
let stepDelay = 125;

bestElement.textContent = formatScore(best);

function formatScore(value) {
  return String(value).padStart(3, "0");
}

function resetGame() {
  snake = [
    { x: 12, y: 12 },
    { x: 11, y: 12 },
    { x: 10, y: 12 },
  ];
  direction = { x: 1, y: 0 };
  queuedDirection = { x: 1, y: 0 };
  score = 0;
  stepDelay = 125;
  scoreElement.textContent = formatScore(score);
  placeFruit();
  draw();
}

function placeFruit() {
  do {
    fruit = {
      x: Math.floor(Math.random() * gridSize),
      y: Math.floor(Math.random() * gridSize),
    };
  } while (snake.some((part) => part.x === fruit.x && part.y === fruit.y));
}

function startGame() {
  if (state === "gameover") resetGame();
  if (state === "ready") resetGame();

  state = "playing";
  overlay.classList.add("hidden");
  pauseLabel.textContent = "Pause";
  pauseIcon.textContent = "II";

  clearInterval(timer);
  timer = setInterval(step, stepDelay);
}

function pauseGame() {
  if (state === "playing") {
    state = "paused";
    clearInterval(timer);
    showOverlay("Paused", "Take a breath", "Press the pause button or P to continue.", "Resume");
  } else if (state === "paused") {
    startGame();
  }
}

function restartGame() {
  clearInterval(timer);
  resetGame();
  state = "ready";
  showOverlay("Ready", "Snake", "Use arrow keys or WASD. Eat the fruit and avoid the walls.", "Start game");
}

function showOverlay(eyebrow, title, text, buttonText) {
  overlayEyebrow.textContent = eyebrow;
  overlayTitle.textContent = title;
  overlayText.textContent = text;
  startButton.textContent = buttonText;
  overlay.classList.remove("hidden");
}

function step() {
  direction = queuedDirection;
  const head = snake[0];
  const nextHead = { x: head.x + direction.x, y: head.y + direction.y };

  const hitWall = nextHead.x < 0 || nextHead.x >= gridSize || nextHead.y < 0 || nextHead.y >= gridSize;
  const hitSelf = snake.some((part) => part.x === nextHead.x && part.y === nextHead.y);

  if (hitWall || hitSelf) {
    gameOver();
    return;
  }

  snake.unshift(nextHead);

  if (nextHead.x === fruit.x && nextHead.y === fruit.y) {
    score += 10;
    scoreElement.textContent = formatScore(score);

    if (score > best) {
      best = score;
      bestElement.textContent = formatScore(best);
      localStorage.setItem("snake-best", String(best));
    }

    placeFruit();
    stepDelay = Math.max(55, 125 - Math.floor(score / 50) * 8);
    clearInterval(timer);
    timer = setInterval(step, stepDelay);
  } else {
    snake.pop();
  }

  draw();
}

function gameOver() {
  state = "gameover";
  clearInterval(timer);
  showOverlay("Game over", String(score).padStart(3, "0"), "The snake hit the wall or itself. Try for a new best.", "Play again");
}

function setDirection(nextDirection) {
  if (state === "ready") startGame();
  if (state !== "playing") return;

  if (nextDirection.x === -direction.x && nextDirection.y === -direction.y) return;
  queuedDirection = nextDirection;
}

function draw() {
  context.fillStyle = "#ebe8dc";
  context.fillRect(0, 0, canvas.width, canvas.height);

  context.strokeStyle = "rgba(23, 28, 24, 0.07)";
  context.lineWidth = 1;
  for (let index = 1; index < gridSize; index += 1) {
    const position = index * cellSize;
    context.beginPath();
    context.moveTo(position, 0);
    context.lineTo(position, canvas.height);
    context.stroke();
    context.beginPath();
    context.moveTo(0, position);
    context.lineTo(canvas.width, position);
    context.stroke();
  }

  context.fillStyle = "#ff6b45";
  context.beginPath();
  context.arc(
    fruit.x * cellSize + cellSize / 2,
    fruit.y * cellSize + cellSize / 2,
    cellSize * 0.34,
    0,
    Math.PI * 2,
  );
  context.fill();

  snake.forEach((part, index) => {
    context.fillStyle = index === 0 ? "#78983f" : "#b9df56";
    context.fillRect(
      part.x * cellSize + 3,
      part.y * cellSize + 3,
      cellSize - 6,
      cellSize - 6,
    );

    if (index === 0) {
      const eyeSize = 3;
      const eyeOffsetX = direction.x * 5;
      const eyeOffsetY = direction.y * 5;
      context.fillStyle = "#171c18";
      context.beginPath();
      context.arc(part.x * cellSize + cellSize / 2 + eyeOffsetX - 5, part.y * cellSize + cellSize / 2 + eyeOffsetY - 4, eyeSize, 0, Math.PI * 2);
      context.arc(part.x * cellSize + cellSize / 2 + eyeOffsetX + 5, part.y * cellSize + cellSize / 2 + eyeOffsetY + 4, eyeSize, 0, Math.PI * 2);
      context.fill();
    }
  });
}

const keyDirections = {
  ArrowUp: { x: 0, y: -1 },
  w: { x: 0, y: -1 },
  W: { x: 0, y: -1 },
  ArrowDown: { x: 0, y: 1 },
  s: { x: 0, y: 1 },
  S: { x: 0, y: 1 },
  ArrowLeft: { x: -1, y: 0 },
  a: { x: -1, y: 0 },
  A: { x: -1, y: 0 },
  ArrowRight: { x: 1, y: 0 },
  d: { x: 1, y: 0 },
  D: { x: 1, y: 0 },
};

document.addEventListener("keydown", (event) => {
  if (keyDirections[event.key]) {
    event.preventDefault();
  }

  if (keyDirections[event.key]) setDirection(keyDirections[event.key]);

  if (event.key === " " || event.key.toLowerCase() === "p") {
    event.preventDefault();
    pauseGame();
  }

  if (event.key === "Enter" && (state === "ready" || state === "gameover")) {
    startGame();
  }
});

document.querySelectorAll("[data-direction]").forEach((button) => {
  button.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    const directions = {
      up: { x: 0, y: -1 },
      down: { x: 0, y: 1 },
      left: { x: -1, y: 0 },
      right: { x: 1, y: 0 },
    };
    setDirection(directions[button.dataset.direction]);
  });
});

startButton.addEventListener("click", () => {
  if (state === "paused") pauseGame();
  else startGame();
});
pauseButton.addEventListener("click", pauseGame);
restartButton.addEventListener("click", restartGame);

resetGame();
