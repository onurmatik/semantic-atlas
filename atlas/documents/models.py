import hashlib

from django.db import models
from pgvector.django import VectorField, L2Distance, HnswIndex


class Document(models.Model):
    file = models.FileField(upload_to='documents/', null=True, blank=True)
    file_hash = models.CharField(max_length=64, blank=True)

    title = models.CharField(max_length=500, blank=True)
    source = models.CharField(max_length=500, blank=True)  # "PDF", "Website", "Uploaded"
    created_at = models.DateTimeField(auto_now_add=True)

    metadata = models.JSONField(default=dict, blank=True)
    # page count, original file hash, language, authors, etc.

    embedding = VectorField(dimensions=1536, blank=True, null=True)

    class Meta:
        indexes = [
            HnswIndex(
                name='document_embedding_hnsw',
                fields=['embedding'],
                m=16,
                ef_construction=64,
                opclasses=['vector_l2_ops']
            )
        ]

    def save(self, *args, **kwargs):
        if self.file and not self.file_hash:
            self.file_hash = hashlib.sha256(self.file.read()).hexdigest()
            self.file.seek(0)
        super().save(*args, **kwargs)

    def __str__(self):
        return self.title or f"Document {self.id}"


class DocumentBlock(models.Model):
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="blocks")

    parent = models.ForeignKey(
        "self",
        null=True, blank=True,
        on_delete=models.CASCADE,
        related_name="children"
    )

    order = models.IntegerField()
    block_type = models.CharField(max_length=50, default="paragraph")
    # eg: "section", "subsection", "paragraph", "sentence", "table", "list_item", "header" ...

    text = models.TextField(blank=True, default="")
    metadata = models.JSONField(default=dict, blank=True)
    # page_number, heading_level, OCR confidence, etc.

    embedding = VectorField(dimensions=1536, blank=True, null=True)

    class Meta:
        ordering = ["order"]
        indexes = [
            models.Index(fields=["document", "order"]),
            HnswIndex(
                name='documentblock_embedding_hnsw',
                fields=['embedding'],
                m=16,
                ef_construction=64,
                opclasses=['vector_l2_ops']
            )
        ]
