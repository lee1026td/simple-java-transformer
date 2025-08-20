package transformer.modules.embeddings;

import datastruct.Matrix;
import net.initializer.Initializer;
import net.optimizer.Optimizer;

public class TokenEmbeddings {

    private int dModel;
    private int vocabSize;
    private Matrix tokenEmbeddingTable;     // (voabSize, dModel)
    private double scale;                   // sqrt(dModel)
    private int paddingIdx;                 // PAD token id

    private double[] zeroRow;

    private Matrix dTable;
    private Optimizer optimizer;

    public TokenEmbeddings(int dModel, int vocabSize, int paddingIdx, Optimizer optimizer) {
        this.dModel = dModel;
        this.vocabSize = vocabSize;
        this.paddingIdx = paddingIdx;
        tokenEmbeddingTable = Initializer.init(vocabSize, dModel, Initializer.InitType.XAVIER);
        scale = Math.sqrt(dModel);
        zeroRow = new double[dModel];
        dTable = new Matrix(vocabSize, dModel);
        this.optimizer = optimizer;
    }

    /* single id -> (1, dModel) embedding */
    public Matrix getEmbedding(int id) {
        if(id == paddingIdx) return new Matrix(1, dModel);
        return tokenEmbeddingTable.getRow(id).mulScalar(scale);
    }

    /* sequence ids -> (seqLen, dModel) embedding */
    public Matrix embedSequence(int[] ids) {
        Matrix res = new Matrix(ids.length, dModel);

        for(int i=0;i<ids.length;i++) {
            res.setRow(i, getEmbedding(ids[i]));
        }

        return res;
    }

    public int getPaddingIdx() {
        return paddingIdx;
    }

    private void clampPadRow() {
        if(paddingIdx != -1) tokenEmbeddingTable.setRow(paddingIdx, zeroRow);
    }

    public void backward(int[] ids, Matrix dH, boolean scaledBySqrtD) {
        dTable = Initializer.fill(dTable.getRowDim(), dTable.getColDim(), 0.0);

        final int T = ids.length;
        final double s = scaledBySqrtD ? Math.sqrt(dModel) : 1.0;

        for(int i=0;i<T;i++) {
            int id = ids[i];

            if(id < 0 || id >= vocabSize) continue;
            if(id == paddingIdx) continue;

            double[][] g = dH.getRow(i).getArray();
            for(int j=0;j<dModel;j++) g[0][j] *= s;


            dTable.getRow(id).addInPlace(new Matrix(g));
        }
    }

    public void update() {
        optimizer.update(tokenEmbeddingTable, dTable, null, null);
        clampPadRow();
        dTable.fill(0.0);
    }
}
