import numpy as np
import supervision as sv
from sklearn.cluster import KMeans
from sports.common.view import ViewTransformer
from sports.configs.soccer import SoccerPitchConfiguration

CONFIG = SoccerPitchConfiguration()


class FormationDetector:
    """
    Oyuncuların pitch koordinatlarına göre takım dizilişini tahmin eder.
    Her N frame'de bir güncellenir.
    Örnek: 4-3-3, 4-4-2, 3-5-2
    """

    def __init__(self, update_interval: int = 125):
        """
        Args:
            update_interval: Kaç frame'de bir formation güncellenir.
                             25 FPS videoda 125 = her 5 saniyede bir.
        """
        self.update_interval = update_interval
        self.frame_count = 0
        # team_id → formation string (örn. "4-3-3")
        self.formations: dict[int, str] = {0: "?-?-?", 1: "?-?-?"}

    def _get_pitch_coords(
        self,
        players: sv.Detections,
        keypoints: sv.KeyPoints,
    ) -> np.ndarray | None:
        """Oyuncu frame koordinatlarını pitch koordinatlarına çevirir."""
        kp_mask = (keypoints.xy[0][:, 0] > 1) & (keypoints.xy[0][:, 1] > 1)
        if kp_mask.sum() < 4:
            return None

        try:
            transformer = ViewTransformer(
                source=keypoints.xy[0][kp_mask].astype(np.float32),
                target=np.array(CONFIG.vertices)[kp_mask].astype(np.float32),
            )
            frame_xy = players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            return transformer.transform_points(frame_xy)
        except Exception:
            return None

    def _estimate_formation(self, pitch_xy: np.ndarray) -> str:
        """
        Pitch koordinatlarından formation tahmin eder.

        Yaklaşım:
        1. Y eksenine göre sırala (savunma → hücum yönü)
        2. Kalecinin en geride olduğunu varsay, onu çıkar
        3. Kalan oyuncuları X koordinatına göre satırlara grupla
        4. Satır oyuncu sayılarını formation string'e çevir
        """
        if len(pitch_xy) < 7:
            return "?"

        # Y eksenine göre sırala
        sorted_by_y = pitch_xy[np.argsort(pitch_xy[:, 1])]

        # Kaleci en gerideki oyuncu — onu çıkar
        outfield = sorted_by_y[1:]  # ilk oyuncu = kaleci

        if len(outfield) < 6:
            return "?"

        # Kaç satır olacağını belirle (2, 3 veya 4 satır)
        n_lines = self._find_optimal_lines(outfield)

        # KMeans ile satırlara ayır
        try:
            kmeans = KMeans(n_clusters=n_lines, n_init=10, random_state=42)
            labels = kmeans.fit_predict(outfield[:, 1].reshape(-1, 1))
        except Exception:
            return "?"

        # Her satırdaki oyuncu sayısını bul
        centers = kmeans.cluster_centers_.flatten()
        sorted_center_idx = np.argsort(centers)  # savunmadan hücuma

        line_counts = []
        for idx in sorted_center_idx:
            count = int(np.sum(labels == idx))
            line_counts.append(count)

        return "-".join(str(c) for c in line_counts)

    def _find_optimal_lines(self, coords: np.ndarray) -> int:
        """
        Oyuncu sayısına göre kaç satır kullanılacağını belirler.
        """
        n = len(coords)
        if n <= 8:
            return 2
        elif n <= 11:
            return 3
        else:
            return 4

    def update(
        self,
        players: sv.Detections,
        players_team_id: np.ndarray,
        keypoints: sv.KeyPoints,
    ) -> None:
        """
        Her frame'de çağır. update_interval'e göre formation günceller.

        Args:
            players: Oyuncu detections.
            players_team_id: Her oyuncunun takım ID'si.
            keypoints: Pitch keypoints.
        """
        self.frame_count += 1

        if self.frame_count % self.update_interval != 0:
            return

        if len(players) == 0:
            return

        for team_id in [0, 1]:
            team_mask = players_team_id == team_id
            team_players = players[team_mask]

            if len(team_players) < 7:
                continue

            pitch_xy = self._get_pitch_coords(team_players, keypoints)
            if pitch_xy is None:
                continue

            self.formations[team_id] = self._estimate_formation(pitch_xy)

    def get_formations(self) -> dict[int, str]:
        """Mevcut formation'ları döner. {team_id: formation_string}"""
        return dict(self.formations)

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """
        Frame'in sağ üst köşesine formation bilgisi çizer.

        Args:
            frame: Annotate edilecek frame.

        Returns:
            Annotate edilmiş frame.
        """
        import cv2

        h, w = frame.shape[:2]

        box_w, box_h = 280, 70
        box_x = w - box_w - 20
        box_y = 20

        # Yarı saydam arka plan
        overlay = frame.copy()
        cv2.rectangle(overlay, (box_x, box_y),
                      (box_x + box_w, box_y + box_h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        # Başlık
        cv2.putText(frame, "Formation",
                    (box_x + 10, box_y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        # Team A (pembe)
        cv2.putText(frame, f"A: {self.formations[0]}",
                    (box_x + 10, box_y + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (147, 20, 255), 2)

        # Team B (mavi)
        cv2.putText(frame, f"B: {self.formations[1]}",
                    (box_x + 140, box_y + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 191, 0), 2)

        return frame