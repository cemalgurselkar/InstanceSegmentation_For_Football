import cv2
import numpy as np
import supervision as sv


class HeatmapTracker:
    """
    Oyuncuların frame boyunca pozisyonlarını biriktirir,
    maç sonunda PNG olarak kaydeder.
    """

    def __init__(self, frame_width: int, frame_height: int, blur_radius: int = 25):
        self.width = frame_width
        self.height = frame_height
        self.blur_radius = blur_radius
        self.accumulator = {
            0: np.zeros((frame_height, frame_width), dtype=np.float32),
            1: np.zeros((frame_height, frame_width), dtype=np.float32),
        }

    def update(self, players: sv.Detections, players_team_id: np.ndarray) -> None:
        if len(players) == 0:
            return
        coords = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
        for i, (x, y) in enumerate(coords.astype(int)):
            team_id = int(players_team_id[i]) if i < len(players_team_id) else 0
            if team_id not in self.accumulator:
                continue
            if 0 <= x < self.width and 0 <= y < self.height:
                cv2.circle(
                    self.accumulator[team_id],
                    (x, y),
                    radius=self.blur_radius,
                    color=1.0,
                    thickness=-1,
                )

    def _render_single(self, team_id: int, background: np.ndarray, alpha: float) -> np.ndarray:
        acc = self.accumulator[team_id]
        if acc.max() == 0:
            return background.copy()
        norm = cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        colormap = cv2.COLORMAP_HOT if team_id == 0 else cv2.COLORMAP_COOL
        heatmap_colored = cv2.applyColorMap(norm, colormap)
        result = background.copy()
        mask = norm > 15
        result[mask] = cv2.addWeighted(result, 1 - alpha, heatmap_colored, alpha, 0)[mask]
        return result

    def render_combined(self, background: np.ndarray = None, alpha: float = 0.6) -> np.ndarray:
        """
        İki takımı farklı renkle tek görüntüde birleştirir.
        Team A → kırmızı/sıcak, Team B → mavi/soğuk
        Çakışan bölgeler → mor (her iki takımın yoğun olduğu alan)
        """
        if background is None:
            background = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            background[:] = (34, 139, 34)
        result = background.copy()
        for team_id in [0, 1]:
            acc = self.accumulator[team_id]
            if acc.max() == 0:
                continue
            norm = cv2.normalize(acc, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            colormap = cv2.COLORMAP_HOT if team_id == 0 else cv2.COLORMAP_COOL
            heatmap_colored = cv2.applyColorMap(norm, colormap)
            mask = norm > 15
            result[mask] = cv2.addWeighted(result, 1 - alpha, heatmap_colored, alpha, 0)[mask]
        return result

    def save(self, output_dir: str, background: np.ndarray = None, alpha: float = 0.7) -> None:
        """
        3 PNG kaydeder:
          heatmap_team_a.png   → Takım A (kırmızı/sıcak)
          heatmap_team_b.png   → Takım B (mavi/soğuk)
          heatmap_combined.png → Her iki takım birlikte
        """
        import os

        if background is None:
            background = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            background[:] = (34, 139, 34)

        for team_id, filename in [(0, 'heatmap_team_a.png'), (1, 'heatmap_team_b.png')]:
            result = self._render_single(team_id, background, alpha)
            path = os.path.join(output_dir, filename)
            cv2.imwrite(path, result)
            print(f"✅ Kaydedildi → {path}")

        combined = self.render_combined(background, alpha)
        path_combined = os.path.join(output_dir, 'heatmap_combined.png')
        cv2.imwrite(path_combined, combined)
        print(f"✅ Kaydedildi → {path_combined}")